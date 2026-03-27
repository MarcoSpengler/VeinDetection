from collections import deque
import logging
import os
import numpy as np
from PyQt5.QtCore import QObject, QThread, QTimer, pyqtSignal, pyqtSlot, Qt
import time

try:
    from PIL import Image
except ImportError:
    Image = None

_log = logging.getLogger("vein.camera_worker")


def _crop_for_record(frame: np.ndarray, crop: dict) -> np.ndarray:
    """
    Crop ``frame`` by removing pixels from each side before saving.

    Keys ``left``, ``right``, ``top``, and ``bottom`` in ``crop`` specify how many
    pixels to drop from that edge. Values are clamped so the slice stays within
    the image; missing keys default to ``0``.

    :param frame: Input image (H, W) or (H, W, C).
    :type frame: np.ndarray

    :param crop: Per-edge crop counts. Recognized keys: ``left``, ``right``,
                 ``top``, ``bottom`` (values coerced with ``int()``).
    :type crop: dict

    :returns: Contiguous copy of the cropped region, or ``frame`` unchanged if
              ``frame`` is ``None``, empty, or the crop window would be empty.
    :rtype: np.ndarray
    """
    if frame is None or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    left = min(max(0, int(crop.get("left", 0))), w - 1)
    right = min(max(0, int(crop.get("right", 0))), w - 1)
    top = min(max(0, int(crop.get("top", 0))), h - 1)
    bottom = min(max(0, int(crop.get("bottom", 0))), h - 1)
    x0, x1 = left, w - right
    y0, y1 = top, h - bottom
    if x1 <= x0 or y1 <= y0:
        return frame
    return np.ascontiguousarray(frame[y0:y1, x0:x1])


def _bytes_to_frame(buf: bytes, w: int, h: int, ch: int) -> np.ndarray:
    """
    Convert raw byte buffer from the SDK into a NumPy image array.

    Parameters
    ----------
    buf : bytes
        Raw image buffer received from the camera SDK.
    w : int
        Image width.
    h : int
        Image height.
    ch : int
        Number of image channels.

    Returns
    -------
    np.ndarray or None
        Decoded image array, or None if the buffer size is invalid.
    """
    # Convert raw bytes into a flat uint8 NumPy array
    arr = np.frombuffer(buf, dtype=np.uint8).copy()

    # Expected number of pixels/values
    exp = w * h * ch

    # Standard case: buffer size matches exactly
    if arr.size == exp:
        return arr.reshape((h, w) if ch == 1 else (h, w, ch))

    # If the total size cannot be split into rows, decoding is not possible
    if arr.size % h != 0:
        return None

    # Handle row padding / pitch from the SDK
    pitch = arr.size // h
    row2d = arr.reshape(h, pitch)

    if ch == 1:
        # Grayscale image: crop to valid width
        return row2d[:, :w].copy()

    # Multi-channel image: crop padded bytes per row
    cut = row2d[:, : w * ch]
    frame_rgb = cut.reshape(h, w, ch)

    # Reverse channel order (likely BGR -> RGB)
    return frame_rgb[..., ::-1]


def _rotate_frame_180(img: np.ndarray) -> np.ndarray:
    """Rotate image 180° (upside-down sensor / mount correction)."""
    return np.rot90(img, 2)


class CameraWorker(QObject):
    """
    Worker object for one camera.

    This class runs camera-related operations in a dedicated QThread to keep
    the GUI responsive. It handles:
    - camera initialization
    - live image acquisition
    - recording control
    - frame buffering
    - emitting frames to the GUI
    """

    # Signal emitted whenever a new frame is ready for display
    frame_captured = pyqtSignal(np.ndarray)

    # Signal emitted if an error occurs inside the worker
    error_occurred = pyqtSignal(str)

    # ------------------------------------------------------------------
    # Internal control signals
    # These are emitted from the GUI thread and executed in the worker
    # thread via queued connections.
    # ------------------------------------------------------------------
    _sig_start_live = pyqtSignal()
    _sig_stop_live = pyqtSignal()
    _sig_start_record = pyqtSignal()
    _sig_stop_record = pyqtSignal()
    _sig_init = pyqtSignal()
    _sig_shutdown = pyqtSignal()
    _sig_set_auto_exp = pyqtSignal()

    def __init__(self, cam, cam_id: int, parent=None, dir=None, config=None):
        """
        Initialize the worker for one camera.

        Parameters
        ----------
        cam : object
            Camera object provided by the SDK.
        cam_id : int
            Camera identifier.
        parent : QObject, optional
            Optional Qt parent object.
        dir : str, optional
            Output directory for recording.
        config : dict, optional
            Camera configuration parameters such as fps, exposure and gain.
        """
        super().__init__(parent)

        self.cam = cam
        self.cam_id = cam_id
        self.dir = dir
        self.config = config
        self._record_dir = dir
        self._record_ext = "raw"
        self._frame_count = 0
        self._record_crop = {"left": 0, "right": 0, "top": 0, "bottom": 0}
        self._rotate_180 = bool((config or {}).get("rotate_180", True))

        # Read static camera properties once
        self._h = self.cam.get_height()
        self._w = self.cam.get_width()
        self._ch = self.cam.get_channels()

        # Store current exposure and helper state variables
        self._current_exp = self.config["exp_time"]
        self._auto_exp_remaining = 0
        self._last_frame = None

        # Apply initial camera settings
        self.cam.set_fps(self.config["fps"])
        self.cam.set_gain(self.config["gain"][0], self.config["gain"][1])
        self.cam.set_exposure_time(self.config["exp_time"])

        # Small frame queue:
        # only the most recent frames are kept to avoid lag in the GUI
        self._queue = deque(maxlen=5)

        # Create dedicated worker thread and move this object into it
        self._thread = QThread(parent)
        self.moveToThread(self._thread)

        # Runtime state flags
        self._timer = None
        self._capturing = False
        self._live_enabled = False
        self._recording = False
        self._cb_ref = None
        self._logged_first_sdk_frame = False
        self._logged_first_emit = False

        # ------------------------------------------------------------------
        # Connect control signals to implementation methods
        # QueuedConnection ensures thread-safe execution in the worker thread
        # ------------------------------------------------------------------
        self._sig_start_live.connect(self._start_live_impl, Qt.QueuedConnection)
        self._sig_stop_live.connect(self._stop_live_impl, Qt.QueuedConnection)
        self._sig_start_record.connect(self._start_record_impl, Qt.QueuedConnection)
        self._sig_stop_record.connect(self._stop_record_impl, Qt.QueuedConnection)
        self._sig_shutdown.connect(self._shutdown_impl, Qt.QueuedConnection)

        # Thread-start hook
        self._thread.started.connect(self._on_thread_started)

        # Run initialization inside the worker thread
        self._sig_init.connect(self._self_initialising_impl, Qt.QueuedConnection)

        # Start the worker thread
        self._thread.start()

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------
    def _ensure_capturing(self):
        """
        Start camera capturing if it is not already running.
        """
        if not self._capturing:
            _log.info("cam %s: calling cam.start_capturing()", self.cam_id)
            self.cam.start_capturing()
            self._capturing = True
            _log.info("cam %s: start_capturing returned", self.cam_id)

    @pyqtSlot()
    def _self_initialising_impl(self):
        """
        One-time initialization workaround executed inside the worker thread.

        Workflow:
        1. Bind the SDK callback once.
        2. Ensure output directory exists.
        3. Start and stop recording once as a workaround for an SDK issue.
        4. Delete any files created during that dummy recording.
        5. Keep capturing enabled permanently.
        6. Keep live display disabled until explicitly started.
        """
        try:
            # Bind callback once and keep a strong reference to it
            if self._cb_ref is None:
                self.cam.bind_callback(self._sdk_callback)
                self._cb_ref = self._sdk_callback

            # Ensure the output directory exists and capture current contents
            if self.dir:
                os.makedirs(self.dir, exist_ok=True)
                before = set(os.listdir(self.dir))
            else:
                before = set()

            # SDK workaround:
            # briefly start/stop recording once to stabilize later operation
            self.cam.start_recording()
            time.sleep(0.2)  # some SDKs need a short delay here
            self.cam.stop_recording()

            # Remove any files created during the dummy recording
            if self.dir:
                after = set(os.listdir(self.dir))
                created = sorted(after - before)
                for fname in created:
                    try:
                        os.remove(os.path.join(self.dir, fname))
                    except Exception:
                        pass

            # Keep camera capturing active after initialization
            self._ensure_capturing()

            # Live view and recording remain disabled until explicitly started
            self._live_enabled = False
            self._recording = False

        except Exception as e:
            self.error_occurred.emit(f"init: {e}")

    # ------------------------------------------------------------------
    # Thread setup
    # ------------------------------------------------------------------
    @pyqtSlot()
    def _on_thread_started(self):
        """
        Called when the worker thread starts.

        Creates a polling timer that periodically checks the internal frame
        queue and emits the most recent frame to the GUI.
        """
        # Poll timer used only for frame emission to the GUI
        self._timer = QTimer()
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._poll_and_emit)
        self._timer.start()

        # Trigger initialization inside the worker thread
        self._sig_init.emit()

    def wait(self, msecs: int = -1):
        """
        Wait for the internal worker thread to finish.

        Parameters
        ----------
        msecs : int
            Timeout in milliseconds. -1 means wait indefinitely.
        """
        self._thread.wait(msecs)

    # ------------------------------------------------------------------
    # SDK callback
    # ------------------------------------------------------------------
    def _sdk_callback(self, data, size, ts, flags):
        """
        Callback function invoked by the camera SDK when a frame arrives.

        Parameters
        ----------
        data :
            Raw image buffer.
        size :
            Buffer size.
        ts :
            Timestamp from the SDK.
        flags :
            Additional SDK-specific flags.
        """
        need_frame = self._live_enabled or (self._recording and self._record_ext == "png")
        if not need_frame:
            return

        # Convert raw bytes into NumPy image
        img = _bytes_to_frame(data, self._w, self._h, self._ch)

        if img is None:
            return

        if self._rotate_180:
            img = _rotate_frame_180(img)

        if self._live_enabled:
            self._queue.append(img)
            if not self._logged_first_sdk_frame:
                self._logged_first_sdk_frame = True
                _log.info(
                    "cam %s: first frame in SDK callback (queued, shape=%s)",
                    self.cam_id,
                    getattr(img, "shape", None),
                )

        if self._recording and self._record_ext == "png" and Image is not None and self._record_dir:
            try:
                rec_img = _crop_for_record(img, self._record_crop)
                path = os.path.join(self._record_dir, f"frame_{self._frame_count:06d}.png")
                if self._ch == 1:
                    Image.fromarray(rec_img, mode="L").save(path)
                else:
                    Image.fromarray(rec_img, mode="RGB").save(path)
                self._frame_count += 1
            except Exception as e:
                self.error_occurred.emit(f"PNG save: {e}")

    # ------------------------------------------------------------------
    # Public API
    # These methods may safely be called from the GUI thread.
    # They emit internal control signals that are executed in the worker thread.
    # ------------------------------------------------------------------
    def set_auto_exposure(self):
        """
        Start a smooth auto-exposure sequence.

        Note:
        The corresponding implementation is not present yet in this file.
        """
        self._auto_exp_remaining = 25
        print(f"[Cam {self.cam_id}] Smooth auto-exposure started.")

    def start_live(self):
        """Request live view start."""
        self._sig_start_live.emit()

    def stop_live(self):
        """Request live view stop."""
        self._sig_stop_live.emit()

    def start_record(self):
        """Request recording start."""
        self._sig_start_record.emit()

    def stop_record(self):
        """Request recording stop."""
        self._sig_stop_record.emit()

    def shutdown(self):
        """Request full worker shutdown and stop thread event loop."""
        self._sig_shutdown.emit()
        self._thread.quit()

    def set_file_path(self, directory: str, ext: str = "raw"):
        """
        Set the output path for recorded files.

        Parameters
        ----------
        directory : str
            Target directory.
        ext : str
            File extension: "raw" (SDK writes raw) or "png" (worker writes PNGs).
        """
        try:
            self._record_dir = directory
            self._record_ext = (ext or "raw").lower()
            if directory:
                os.makedirs(directory, exist_ok=True)
            if self._record_ext == "raw":
                self.cam.set_file_path(directory, "raw")
        except Exception as e:
            self.error_occurred.emit(f"set_file_path: {e}")

    def set_record_crop(self, crop: dict):
        """Set per-side crop (left/right/top/bottom) applied to saved PNG frames."""
        try:
            self._record_crop = {
                "left": int(crop.get("left", 0)),
                "right": int(crop.get("right", 0)),
                "top": int(crop.get("top", 0)),
                "bottom": int(crop.get("bottom", 0)),
            }
        except Exception as e:
            self.error_occurred.emit(f"set_record_crop: {e}")

    # ------------------------------------------------------------------
    # Internal implementations
    # These methods are executed inside the worker thread.
    # ------------------------------------------------------------------
    @pyqtSlot()
    def _start_live_impl(self):
        """
        Enable live image acquisition.
        """
        _log.info("cam %s: _start_live_impl enter", self.cam_id)
        try:
            self._ensure_capturing()
            self._live_enabled = True
            _log.info("cam %s: _start_live_impl live enabled OK", self.cam_id)
        except Exception as e:
            self.error_occurred.emit(f"start_live: {e}")

    @pyqtSlot()
    def _stop_live_impl(self):
        """
        Disable live image acquisition and clear buffered frames.
        """
        try:
            if self._live_enabled:
                self._live_enabled = False
                self._queue.clear()
        except Exception as e:
            self.error_occurred.emit(f"stop_live: {e}")

    @pyqtSlot()
    def _start_record_impl(self):
        """
        Start recording if not already active.
        For raw: use SDK. For PNG: write frames in callback.
        """
        try:
            if not self._recording:
                if self._record_ext == "png" and Image is None:
                    self.error_occurred.emit("PNG export requires Pillow. Install with: pip install Pillow")
                    return
                self._ensure_capturing()
                if self._record_ext == "raw":
                    self.cam.start_recording()
                else:
                    self._frame_count = 0
                self._recording = True
        except Exception as e:
            self.error_occurred.emit(f"start_record: {e}")

    @pyqtSlot()
    def _stop_record_impl(self):
        """
        Stop recording if currently active.
        """
        try:
            if self._recording:
                if self._record_ext == "raw":
                    self.cam.stop_recording()
                self._recording = False
        except Exception as e:
            self.error_occurred.emit(f"stop_record: {e}")

    @pyqtSlot()
    def _shutdown_impl(self):
        """Stop recording/live/capture and detach callback for safe teardown."""
        try:
            self._live_enabled = False
            if self._timer is not None:
                self._timer.stop()
            self._queue.clear()
            if self._recording:
                if self._record_ext == "raw":
                    self.cam.stop_recording()
                self._recording = False
            if self._capturing:
                self.cam.stop_capturing()
                self._capturing = False
            try:
                self.cam.unbind_callback()
            except Exception:
                pass
            self._cb_ref = None
        except Exception as e:
            self.error_occurred.emit(f"shutdown: {e}")

    # ------------------------------------------------------------------
    # Frame emission
    # ------------------------------------------------------------------
    @pyqtSlot()
    def _poll_and_emit(self):
        """
        Emit the most recent frame from the internal queue.

        Strategy:
        - Pop the newest frame
        - Clear the rest of the queue
        - Emit only the latest image to keep GUI display responsive
        """
        if self._queue:
            img = self._queue.pop()
            self._queue.clear()
            self._last_frame = img
            if not self._logged_first_emit:
                self._logged_first_emit = True
                _log.info(
                    "cam %s: first frame_captured.emit (shape=%s)",
                    self.cam_id,
                    getattr(img, "shape", None),
                )
            self.frame_captured.emit(img)
