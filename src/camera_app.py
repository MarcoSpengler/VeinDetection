import os
import numpy as np
from datetime import datetime  # currently unused in this file

# PyQt modules for GUI, images and Qt core functionality
from PyQt5 import QtWidgets, QtGui, QtCore

# Custom camera worker handling acquisition in a separate thread
from camera_worker import CameraWorker
from camera_calibration import CropRect, apply_crop
from hand_segmentation import (
    blend_overlay_rgb,
    blend_rgb_mask_on_nir,
    mask_preview_rgb,
    segment_hand_from_background,
    segment_hand_nir,
    segment_hand_rgb,
)

# Fullscreen projector window: screen index from QGuiApplication.screens() (0 = primary).
# Use 1 when the projector is the second monitor; falls back to 0 if only one screen exists.
PROJECTOR_SCREEN_INDEX = 1

# Default left margin (px) on the projector image for alignment with camera crops.
PROJECTOR_LEFT_MARGIN_DEFAULT_PX = 254

# OpenCV HSV bounds for RGB hand mask (G channel cleared before cvtColor); see segment_hand_rgb.
RGB_HSV_DEFAULT_LOWER = (0, 40, 50)
RGB_HSV_DEFAULT_UPPER = (25, 255, 255)


def _numpy_to_qimage(frame: np.ndarray) -> QtGui.QImage:
    """QImage wants bytes + bytes-per-line; numpy only gives a memoryview on some builds."""
    a = np.ascontiguousarray(frame)
    h, w = a.shape[:2]
    bpl = w if a.ndim == 2 else w * a.shape[2]
    fmt = QtGui.QImage.Format_Grayscale8 if a.ndim == 2 else QtGui.QImage.Format_RGB888
    return QtGui.QImage(a.tobytes(), w, h, bpl, fmt).copy()


class ProjectorOverlayWindow(QtWidgets.QWidget):
    """Separate top-level window for the mask only (move to second monitor / projector)."""

    def __init__(self):
        super().__init__(None)
        self._owner = None  # CameraApp; used when the user closes this window
        self.setWindowFlags(
            QtCore.Qt.Window
            | QtCore.Qt.WindowCloseButtonHint
            | QtCore.Qt.WindowMinMaxButtonsHint
        )
        self.setWindowTitle("Projektor: Hand-Maske")
        self.setStyleSheet("background-color: black;")
        self._label = QtWidgets.QLabel()
        self._label.setAlignment(QtCore.Qt.AlignCenter)
        self._label.setStyleSheet("background-color: black;")
        self._label.setScaledContents(True)
        self._label.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Expanding,
        )
        self._layout = QtWidgets.QVBoxLayout()
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.addWidget(self._label)
        self.setLayout(self._layout)
        self.resize(1280, 720)

    def set_left_margin_px(self, px: int):
        """Empty black strip on the left so the mask can line up with physical projection."""
        px = max(0, int(px))
        self._layout.setContentsMargins(px, 0, 0, 0)

    def set_image_rgb(self, rgb: np.ndarray):
        if rgb.size == 0:
            return
        self._label.setPixmap(QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb)))

    def closeEvent(self, event):
        owner = self._owner
        self._owner = None
        if owner is not None:
            owner._on_projector_window_closed()
        event.accept()


class CameraApp(QtWidgets.QWidget):
    """
    Main GUI for controlling and displaying two cameras.

    Responsibilities:
    - Construct the graphical user interface
    - Start/stop live camera streaming
    - Start/stop recording
    - Display incoming frames
    - Handle camera errors
    - Cleanly shut down camera workers and the camera manager
    """

    def __init__(self, cam_manager, parent=None):
        """
        Initialize the GUI with an existing camera manager.

        Parameters
        ----------
        cam_manager : object
            Camera manager responsible for handling connected cameras.
        parent : QWidget, optional
            Optional Qt parent widget.
        """
        super().__init__(parent)

        # Window configuration
        self.setWindowTitle("Kamera GUI")
        self.setStyleSheet("background-color: #A7C7E7;")
        self.resize(1920, 780)

        # ------------------------------------------------------------------
        # Image display labels for the two camera streams
        # ------------------------------------------------------------------
        self.label1 = QtWidgets.QLabel("Kein Bild")
        self.label1.setFixedSize(940, 720)
        self.label1.setStyleSheet("border: 2px white")

        self.label2 = QtWidgets.QLabel("Kein Bild")
        self.label2.setFixedSize(940, 720)
        self.label2.setStyleSheet("border: 2px white")

        # ------------------------------------------------------------------
        # Crop/offset (pixels from each side) for alignment with projector.
        # Order: left, right, top, bottom — matches the on-screen image (same as sliders).
        # ------------------------------------------------------------------
        self._crop_max = 1000
        # Defaults: pixels trimmed per side (left, right, top, bottom); UI hidden for now.
        self._crop1 = {"left": 0, "right": 649, "top": 175, "bottom": 195}  # RGB
        self._crop2 = {"left": 475, "right": 194, "top": 649, "bottom": 481}  # NIR
        self._projector_window = None

        # Last frames (for background capture) and reference backgrounds
        self._last_frame_rgb = None
        self._last_frame_nir = None
        self._bg_rgb = None
        self._bg_nir = None
        self._last_rgb_mask_cropped = None  # for RGB→NIR alignment preview

        self._rgb_hsv_lower = {
            "h": RGB_HSV_DEFAULT_LOWER[0],
            "s": RGB_HSV_DEFAULT_LOWER[1],
            "v": RGB_HSV_DEFAULT_LOWER[2],
        }
        self._rgb_hsv_upper = {
            "h": RGB_HSV_DEFAULT_UPPER[0],
            "s": RGB_HSV_DEFAULT_UPPER[1],
            "v": RGB_HSV_DEFAULT_UPPER[2],
        }

        # ------------------------------------------------------------------
        # Control buttons for live view and recording
        # ------------------------------------------------------------------
        self.start_live_button = QtWidgets.QPushButton("Start Live")
        self.start_record_button = QtWidgets.QPushButton("Start Aufnahme")

        self.stop_live_button = QtWidgets.QPushButton("Stop Live")
        self.stop_live_button.setEnabled(False)

        self.stop_record_button = QtWidgets.QPushButton("Stop Aufnahme")
        self.stop_record_button.setEnabled(False)

        # Record format: Raw (SDK) or PNG (smaller files)
        self.record_format_combo = QtWidgets.QComboBox()
        self.record_format_combo.addItems(["Raw", "PNG"])
        self.record_format_combo.setToolTip("Raw: large uncompressed. PNG: compressed, smaller.")
        format_label = QtWidgets.QLabel("Aufnahme-Format:")

        self.hand_overlay_check = QtWidgets.QCheckBox("Hand-Overlay")
        self.hand_overlay_check.setChecked(True)
        self.hand_overlay_check.setToolTip(
            "Hand-Maske einblenden. Mit gespeichertem Hintergrund: Differenz zum Leerbild; "
            "sonst RGB per Hautfarbe, NIR per Otsu."
        )

        self.bg_capture_button = QtWidgets.QPushButton("Hintergrund aufnehmen")
        self.bg_capture_button.setToolTip(
            "Szene ohne Hand/Gegenstand aufnehmen. Statisches Licht (z. B. Kegel) wird dann ignoriert."
        )
        self.bg_clear_button = QtWidgets.QPushButton("Hintergrund löschen")
        self.bg_clear_button.setToolTip("Referenzbilder entfernen → wieder Fallback-Algorithmus.")

        self.bg_diff_spin = QtWidgets.QSpinBox()
        self.bg_diff_spin.setRange(5, 120)
        self.bg_diff_spin.setValue(25)
        self.bg_diff_spin.setPrefix("Δ ")
        self.bg_diff_spin.setToolTip("Pixel-Differenz Hintergrund vs. live (höher = weniger empfindlich).")

        self.bg_status_label = QtWidgets.QLabel("Hintergrund: —")
        self.bg_status_label.setMinimumWidth(180)

        self.projector_overlay_button = QtWidgets.QPushButton("Projektor-Fenster")
        self.projector_overlay_button.setCheckable(True)
        self.projector_overlay_button.setToolTip(
            "Zweites Fenster nur mit Hand-Maske (grün auf grau), z. B. für Beamer-Anpassung. "
            "Quelle wählen: NIR passt zur NIR-Kalibrierung; RGB zur sichtbaren Kamera."
        )

        self.projector_source_combo = QtWidgets.QComboBox()
        self.projector_source_combo.addItems(["NIR-Maske", "RGB-Maske"])
        self.projector_source_combo.setMinimumWidth(140)
        self.projector_source_combo.setToolTip(
            "Welche Segmentierung auf den Projektor geht. NIR: oft robuster, Rand/Crop wie Cam2. "
            "RGB: näher am sichtbaren Bild (Cam1), kann andere Bildgröße haben."
        )

        self.projector_left_margin_slider = QtWidgets.QSpinBox()
        self.projector_left_margin_slider.setRange(0, 500)
        self.projector_left_margin_slider.setValue(PROJECTOR_LEFT_MARGIN_DEFAULT_PX)
       
        self.projector_left_margin_slider.setToolTip(
            "Linker Rand auf dem Projektor (Pixel), zur Ausrichtung mit den Kamera-Crops."
        )
        self.projector_left_margin_value_label = QtWidgets.QLabel()
        self._update_projector_margin_value_label()

        self.rgb_mask_on_nir_check = QtWidgets.QCheckBox("RGB-Maske auf NIR (Vorschau)")
        self.rgb_mask_on_nir_check.setToolTip(
            "Zeigt die RGB-Segmentierung über dem NIR-Bild (Kalibrierung der seitlichen "
            "Verschiebung zwischen RGB- und NIR-Kamera / Projektor)."
        )
        self.rgb_nir_offset_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.rgb_nir_offset_slider.setRange(-50, 50)
        self.rgb_nir_offset_slider.setValue(0)
        self.rgb_nir_offset_slider.setMinimumWidth(180)
        self.rgb_nir_offset_slider.setToolTip(
            "Horizontaler Versatz der RGB-Maske auf dem NIR-Bild (Pixel): "
            "positiv = Maske nach rechts, negativ = nach links."
        )
        self.rgb_nir_offset_slider.setEnabled(False)
        self.rgb_nir_offset_value_label = QtWidgets.QLabel("0 px")
        self.rgb_nir_offset_value_label.setMinimumWidth(56)

        # ------------------------------------------------------------------
        # Unified button styling
        # ------------------------------------------------------------------
        button_style = """
        QPushButton {
            background-color: #3A7BD5;
            color: white;
            border: none;
            border-radius: 8px;
            padding: 8px 12px;
            font-weight: 600;
            font-size: 14px;
            min-height: 36px;
        }

        QPushButton:hover {
            background-color: #356fbe;
        }

        QPushButton:pressed {
            background-color: #2f63ab;
        }

        QPushButton:disabled {
            background-color: #9bb7e3;
            color: #f0f3fa;
        }
        """

        # Apply style and shadow effect to buttons
        for btn in [
            self.start_live_button,
            self.start_record_button,
            self.stop_live_button,
            self.stop_record_button,
            self.bg_capture_button,
            self.bg_clear_button,
            self.projector_overlay_button,
        ]:
            btn.setStyleSheet(button_style)

            shadow = QtWidgets.QGraphicsDropShadowEffect()
            shadow.setBlurRadius(20)
            shadow.setOffset(0, 5)
            shadow.setColor(QtGui.QColor(0, 0, 0, 60))
            btn.setGraphicsEffect(shadow)


        # ------------------------------------------------------------------
        # Connect button signals to application logic
        # ------------------------------------------------------------------
        self.start_live_button.clicked.connect(self.start_stream)
        self.stop_live_button.clicked.connect(self.stop_stream)
        self.start_record_button.clicked.connect(self.start_record)
        self.stop_record_button.clicked.connect(self.stop_record)
        self.projector_overlay_button.toggled.connect(self._on_projector_toggled)
        self.projector_source_combo.currentIndexChanged.connect(self._on_projector_source_changed)
        self.projector_left_margin_slider.valueChanged.connect(self._on_projector_left_margin_changed)
        self.rgb_mask_on_nir_check.toggled.connect(self._on_rgb_mask_on_nir_toggled)
        self.rgb_nir_offset_slider.valueChanged.connect(self._on_rgb_nir_offset_changed)
        self.bg_capture_button.clicked.connect(self._capture_background)
        self.bg_clear_button.clicked.connect(self._clear_background)

        # ------------------------------------------------------------------
        # Layout configuration
        # ------------------------------------------------------------------

        # Horizontal layout for control buttons
        button_layout = QtWidgets.QHBoxLayout()
        button_layout.addWidget(self.start_live_button)
        button_layout.addWidget(self.stop_live_button)
        button_layout.addWidget(self.start_record_button)
        button_layout.addWidget(self.stop_record_button)
        button_layout.addWidget(format_label)
        button_layout.addWidget(self.record_format_combo)
        button_layout.addWidget(self.hand_overlay_check)
        button_layout.addWidget(self.projector_overlay_button)
        button_layout.addWidget(QtWidgets.QLabel("Projektor:"))
        button_layout.addWidget(self.projector_source_combo)
        self.record_format_combo.currentTextChanged.connect(self._on_record_format_changed)

        bg_layout = QtWidgets.QHBoxLayout()
        bg_layout.addWidget(self.bg_capture_button)
        bg_layout.addWidget(self.bg_clear_button)
        bg_layout.addWidget(QtWidgets.QLabel("Schwellwert:"))
        bg_layout.addWidget(self.bg_diff_spin)
        bg_layout.addWidget(self.bg_status_label)
        bg_layout.addStretch(1)

        projector_align_layout = QtWidgets.QHBoxLayout()
        projector_align_layout.addWidget(QtWidgets.QLabel("Projektor Rand links:"))
        projector_align_layout.addWidget(self.projector_left_margin_slider)
        projector_align_layout.addWidget(self.projector_left_margin_value_label)
        projector_align_layout.addStretch(1)

        rgb_nir_align_layout = QtWidgets.QHBoxLayout()
        rgb_nir_align_layout.addWidget(self.rgb_mask_on_nir_check)
        rgb_nir_align_layout.addWidget(QtWidgets.QLabel("Versatz X:"))
        rgb_nir_align_layout.addWidget(self.rgb_nir_offset_slider)
        rgb_nir_align_layout.addWidget(self.rgb_nir_offset_value_label)
        rgb_nir_align_layout.addStretch(1)

        self._rgb_hsv_group = self._make_rgb_hsv_panel()

        # Horizontal layout for image displays
        image_layout = QtWidgets.QHBoxLayout()
        image_layout.addWidget(self.label1)
        image_layout.addWidget(self.label2)

        # ------------------------------------------------------------------
        # Crop sliders: 4 per camera (left, right, top, bottom), value in px
        # ------------------------------------------------------------------
        self._crop_sliders_1 = self._make_crop_panel("Cam1 (RGB)", self._crop1)
        self._crop_sliders_2 = self._make_crop_panel("Cam2 (NIR)", self._crop2)

        crop_row = QtWidgets.QHBoxLayout()
        crop_row.addLayout(self._crop_sliders_1)
        crop_row.addLayout(self._crop_sliders_2)

        crop_container = QtWidgets.QWidget()
        crop_container.setLayout(crop_row)
        crop_container.setVisible(False)  # sliders hidden; defaults above still apply

        # Main layout: buttons, images, crop (frames are already 180°-corrected in worker)
        main_layout = QtWidgets.QVBoxLayout()
        main_layout.addLayout(button_layout)
        main_layout.addLayout(bg_layout)
        main_layout.addLayout(projector_align_layout)
        main_layout.addLayout(rgb_nir_align_layout)
        main_layout.addWidget(self._rgb_hsv_group)
        main_layout.addLayout(image_layout)
        main_layout.addWidget(crop_container)
        self.setLayout(main_layout)

        # ------------------------------------------------------------------
        # Camera manager and camera initialization
        # ------------------------------------------------------------------
        self.cam_manager = cam_manager
        cam_count = self.cam_manager.get_cam_count()

        # Two cameras are required
        self.cam_id1 = 0
        self.cam_id2 = 1

        print(f"[APP] Number of cameras detected: {cam_count}")

        if cam_count < 2:
            raise RuntimeError("Two cameras are required.")

        # Retrieve camera objects from the manager
        self.cam1 = self.cam_manager.get_cam(self.cam_id1)
        self.cam2 = self.cam_manager.get_cam(self.cam_id2)

        # ------------------------------------------------------------------
        # Camera configuration parameters
        # ------------------------------------------------------------------
        config1 = {
            "fps": 10,
            "exp_time": 8000,
            "gain": [1.0, 0],
            "rotate_180": True,
        }

        config2 = {
            "fps": 5,
            "exp_time": 10000,
            "gain": [1.0, 0],
            "rotate_180": True,
        }

        # ------------------------------------------------------------------
        # Output directory for recorded data
        # ------------------------------------------------------------------
        self.output_dir = os.path.join(os.getcwd(), "save_dir")
        os.makedirs(self.output_dir, exist_ok=True)

        # Separate folders for each camera
        path1 = os.path.join(self.output_dir, "cam1")
        path2 = os.path.join(self.output_dir, "cam2")

        # ------------------------------------------------------------------
        # Initialize camera workers (each runs in its own QThread)
        # ------------------------------------------------------------------
        # Workers must not have a QObject parent: moveToThread() is invalid otherwise.
        self.cam_thread1 = CameraWorker(
            cam=self.cam1,
            cam_id=self.cam_id1,
            parent=None,
            dir=path1,
            config=config1,
        )

        self.cam_thread2 = CameraWorker(
            cam=self.cam2,
            cam_id=self.cam_id2,
            parent=None,
            dir=path2,
            config=config2,
        )

        # Set base file path and format for saving frames
        self._apply_record_format()

        # ------------------------------------------------------------------
        # Connect worker signals to GUI slots
        # QueuedConnection ensures thread-safe communication with the GUI
        # ------------------------------------------------------------------
        self.cam_thread1.frame_captured.connect(self.update_image1, QtCore.Qt.QueuedConnection)
        self.cam_thread1.error_occurred.connect(self.show_error, QtCore.Qt.QueuedConnection)

        self.cam_thread2.frame_captured.connect(self.update_image2, QtCore.Qt.QueuedConnection)
        self.cam_thread2.error_occurred.connect(self.show_error, QtCore.Qt.QueuedConnection)

        # ------------------------------------------------------------------
        # Internal state flags for UI logic
        # ------------------------------------------------------------------
        self._live_on = False
        self._rec_on = False
        self._update_buttons()
        self._update_rgb_hsv_controls_enabled()

    def _apply_record_format(self):
        """Apply current record format (Raw/PNG) to both camera workers."""
        ext = self.record_format_combo.currentText().strip().lower()
        path1 = os.path.join(self.output_dir, "cam1")
        path2 = os.path.join(self.output_dir, "cam2")
        self.cam_thread1.set_file_path(path1, ext)
        self.cam_thread2.set_file_path(path2, ext)

    def _on_record_format_changed(self):
        """When user changes format, update both workers (only when not recording)."""
        if not self._rec_on:
            self._apply_record_format()

    def _link_slider_spin_int(self, slider, spinbox, on_val):
        """Keep slider and spinbox in sync; call on_val(v) when either changes."""

        def from_slider(v):
            spinbox.blockSignals(True)
            spinbox.setValue(v)
            spinbox.blockSignals(False)
            on_val(v)

        def from_spin(v):
            slider.blockSignals(True)
            slider.setValue(v)
            slider.blockSignals(False)
            on_val(v)

        slider.valueChanged.connect(from_slider)
        spinbox.valueChanged.connect(from_spin)

    def _make_crop_panel(self, title: str, crop_dict: dict):
        """
        Build a panel with 4 slider+spinbox rows (left, right, top, bottom) in px.
        Keys match the displayed image edges.
        """
        group = QtWidgets.QGroupBox(title)
        group.setStyleSheet("QGroupBox { font-weight: bold; }")
        layout = QtWidgets.QVBoxLayout(group)
        sides = ("left", "right", "top", "bottom")
        for side in sides:
            row = QtWidgets.QHBoxLayout()
            name = QtWidgets.QLabel(side.capitalize() + ":")
            name.setMinimumWidth(50)
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(0, self._crop_max)
            slider.setValue(crop_dict[side])
            slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
            slider.setTickInterval(100)
            spin = QtWidgets.QSpinBox()
            spin.setRange(0, self._crop_max)
            spin.setSuffix(" px")
            spin.setMinimumWidth(72)

            def on_val(val, s=side):
                crop_dict[s] = int(val)

            self._link_slider_spin_int(slider, spin, on_val)
            row.addWidget(name)
            row.addWidget(slider, 1)
            row.addWidget(spin)
            layout.addLayout(row)
        group.setLayout(layout)
        out = QtWidgets.QHBoxLayout()
        out.addWidget(group)
        return out

    def _make_rgb_hsv_panel(self):
        """
        Sliders for OpenCV HSV inRange on RGB hand segmentation (after G cleared).
        Disabled while an RGB background model is active.
        """
        group = QtWidgets.QGroupBox("RGB Hand (HSV)")
        group.setStyleSheet("QGroupBox { font-weight: bold; }")
        group.setToolTip(
            "Schwellen für segment_hand_rgb (OpenCV: H 0–179, S/V 0–255). "
            "Nur ohne RGB-Hintergrund aktiv. Grün wird vor HSV entfernt (Venen-Overlay)."
        )
        layout = QtWidgets.QVBoxLayout(group)
        specs = [
            ("H min", "h", 0, 179, self._rgb_hsv_lower),
            ("S min", "s", 0, 255, self._rgb_hsv_lower),
            ("V min", "v", 0, 255, self._rgb_hsv_lower),
            ("H max", "h", 0, 179, self._rgb_hsv_upper),
            ("S max", "s", 0, 255, self._rgb_hsv_upper),
            ("V max", "v", 0, 255, self._rgb_hsv_upper),
        ]
        for label, key, rmin, rmax, d in specs:
            row = QtWidgets.QHBoxLayout()
            name = QtWidgets.QLabel(label + ":")
            name.setMinimumWidth(44)
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(rmin, rmax)
            slider.setValue(d[key])
            spin = QtWidgets.QSpinBox()
            spin.setRange(rmin, rmax)
            spin.setValue(d[key])
            spin.setMinimumWidth(56)

            def on_val(val, k=key, dd=d):
                dd[k] = int(val)
                self._on_rgb_hsv_changed()

            self._link_slider_spin_int(slider, spin, on_val)
            row.addWidget(name)
            row.addWidget(slider, 1)
            row.addWidget(spin)
            layout.addLayout(row)
        return group

    def _on_rgb_hsv_changed(self):
        self._refresh_rgb_views()

    def _refresh_rgb_views(self):
        """Re-run RGB segmentation and refresh Cam1 / projector / RGB-on-NIR from last frame."""
        if self._last_frame_rgb is None:
            return
        self.update_image1(self._last_frame_rgb)

    def _update_rgb_hsv_controls_enabled(self):
        if not hasattr(self, "_rgb_hsv_group"):
            return
        self._rgb_hsv_group.setEnabled(self._bg_rgb is None)

    # ------------------------------------------------------------------
    # Helper function to update button states
    # ------------------------------------------------------------------
    def _update_buttons(self):
        """
        Enable or disable buttons depending on the current
        live-stream and recording state.
        """
        self.start_live_button.setEnabled(not self._live_on)
        self.stop_live_button.setEnabled(self._live_on)

        self.start_record_button.setEnabled(not self._rec_on)
        self.stop_record_button.setEnabled(self._rec_on)

    # ------------------------------------------------------------------
    # Live streaming control
    # ------------------------------------------------------------------
    def start_stream(self):
        """
        Start live streaming on both cameras.

        Camera 2 is started with a short delay to reduce initialization
        conflicts or hardware load peaks.
        """
        self.cam_thread1.start_live()
        QtCore.QTimer.singleShot(300, self.cam_thread2.start_live)

        self._live_on = True
        self._update_buttons()

    def stop_stream(self):
        """Stop live streaming on both cameras."""
        self.cam_thread1.stop_live()
        self.cam_thread2.stop_live()

        self._live_on = False
        self._update_buttons()

    # ------------------------------------------------------------------
    # Recording control
    # ------------------------------------------------------------------
    def start_record(self):
        """
        Start recording on both cameras.

        Camera 1 is started first, followed by camera 2 after a short delay.
        """
        self.cam_thread1.start_record()
        QtCore.QTimer.singleShot(300, self.cam_thread2.start_record)

        self._rec_on = True
        self._update_buttons()

    def stop_record(self):
        """
        Stop recording on both cameras.
        """
        self.cam_thread1.stop_record()
        QtCore.QTimer.singleShot(100, self.cam_thread2.stop_record)

        self._rec_on = False
        self._update_buttons()

    # ------------------------------------------------------------------
    # Image display
    # ------------------------------------------------------------------
    def update_image1(self, frame: np.ndarray):
        """Update GUI image for camera 1 (RGB); frame is already 180°-corrected in the worker."""
        self._last_frame_rgb = np.ascontiguousarray(frame).copy()
        c = self._crop1
        crop_tuple = (c["left"], c["right"], c["top"], c["bottom"])
        crop_rect = CropRect.from_dict(c)
        need_rgb_mask = (
            self.hand_overlay_check.isChecked()
            or (
                self.projector_overlay_button.isChecked()
                and self._projector_source_is_rgb()
            )
            or self.rgb_mask_on_nir_check.isChecked()
        )
        rgb_mask_cropped = None
        if need_rgb_mask:
            try:
                seg = self._segment_rgb(frame)
                fr, _ = apply_crop(frame, crop_rect)
                rgb_mask_cropped, _ = apply_crop(seg.mask, crop_rect)
                self._last_rgb_mask_cropped = np.ascontiguousarray(rgb_mask_cropped)
                if self.hand_overlay_check.isChecked():
                    if fr.ndim == 3 and fr.shape[2] == 3:
                        self._set_label_rgb(self.label1, blend_overlay_rgb(fr, rgb_mask_cropped))
                    else:
                        self._set_label_image(self.label1, frame, crop_tuple)
                else:
                    self._set_label_image(self.label1, frame, crop_tuple)
            except Exception as e:
                print(f"[APP] Hand-Overlay RGB: {e}")
                self._set_label_image(self.label1, frame, crop_tuple)
        else:
            self._set_label_image(self.label1, frame, crop_tuple)

        if self.rgb_mask_on_nir_check.isChecked() and self._last_frame_nir is not None:
            self._redraw_rgb_mask_on_nir_only()

        if self.projector_overlay_button.isChecked() and self._projector_window is not None:
            if rgb_mask_cropped is not None and self._projector_source_is_rgb():
                self._projector_window.set_image_rgb(mask_preview_rgb(rgb_mask_cropped))

    def update_image2(self, frame: np.ndarray):
        """Update GUI image for camera 2 (NIR); frame is already 180°-corrected in the worker."""
        self._last_frame_nir = np.ascontiguousarray(frame).copy()
        c = self._crop2
        crop_tuple = (c["left"], c["right"], c["top"], c["bottom"])
        crop_rect = CropRect.from_dict(c)
        need_nir_mask = self.hand_overlay_check.isChecked() or (
            self.projector_overlay_button.isChecked() and not self._projector_source_is_rgb()
        )
        nir_mask_cropped = None
        if need_nir_mask:
            try:
                seg = self._segment_nir(frame)
                nir_mask_cropped, _ = apply_crop(seg.mask, crop_rect)
            except Exception as e:
                print(f"[APP] Hand-Overlay NIR: {e}")

        rgb_on_nir = (
            self.rgb_mask_on_nir_check.isChecked()
            and self._last_rgb_mask_cropped is not None
        )
        if rgb_on_nir:
            try:
                fr, _ = apply_crop(frame, crop_rect)
                if fr.size == 0:
                    self._set_label_image(self.label2, frame, crop_tuple)
                else:
                    fh, fw = int(fr.shape[0]), int(fr.shape[1])
                    blended = blend_rgb_mask_on_nir(
                        fr,
                        self._last_rgb_mask_cropped,
                        fh,
                        fw,
                        self.rgb_nir_offset_slider.value(),
                    )
                    self._set_label_rgb(self.label2, blended)
            except Exception as e:
                print(f"[APP] RGB-Maske auf NIR: {e}")
                self._set_label_image(self.label2, frame, crop_tuple)
        elif need_nir_mask and nir_mask_cropped is not None:
            try:
                fr, _ = apply_crop(frame, crop_rect)
                if self.hand_overlay_check.isChecked():
                    if fr.ndim == 2:
                        vis = np.stack([fr, fr, fr], axis=-1)
                    else:
                        vis = fr
                    self._set_label_rgb(self.label2, blend_overlay_rgb(vis, nir_mask_cropped))
                else:
                    self._set_label_image(self.label2, frame, crop_tuple)
            except Exception as e:
                print(f"[APP] NIR preview: {e}")
                self._set_label_image(self.label2, frame, crop_tuple)
        else:
            self._set_label_image(self.label2, frame, crop_tuple)

        if self.projector_overlay_button.isChecked() and self._projector_window is not None:
            if nir_mask_cropped is not None and not self._projector_source_is_rgb():
                self._projector_window.set_image_rgb(mask_preview_rgb(nir_mask_cropped))

    def _refresh_nir_preview(self):
        if self._last_frame_nir is None:
            return
        self.update_image2(self._last_frame_nir)

    def _redraw_rgb_mask_on_nir_only(self):
        """Re-blend RGB mask on last NIR frame (no NIR re-segmentation); used for offset slider and RGB updates."""
        if (
            not self.rgb_mask_on_nir_check.isChecked()
            or self._last_rgb_mask_cropped is None
            or self._last_frame_nir is None
        ):
            return
        c = self._crop2
        crop_rect = CropRect.from_dict(c)
        frame = self._last_frame_nir
        try:
            fr, _ = apply_crop(frame, crop_rect)
            if fr.size == 0:
                return
            fh, fw = int(fr.shape[0]), int(fr.shape[1])
            blended = blend_rgb_mask_on_nir(
                fr,
                self._last_rgb_mask_cropped,
                fh,
                fw,
                self.rgb_nir_offset_slider.value(),
            )
            self._set_label_rgb(self.label2, blended)
        except Exception as e:
            print(f"[APP] RGB-Maske auf NIR (Vorschau): {e}")

    def _on_rgb_nir_offset_changed(self, value: int):
        self.rgb_nir_offset_value_label.setText(f"{int(value)} px")
        self._redraw_rgb_mask_on_nir_only()

    def _on_rgb_mask_on_nir_toggled(self, checked: bool):
        self.rgb_nir_offset_slider.setEnabled(checked)
        self._refresh_nir_preview()

    def _segment_rgb(self, frame: np.ndarray):
        if self._bg_rgb is not None and self._bg_rgb.shape[:2] == frame.shape[:2]:
            return segment_hand_from_background(
                frame, self._bg_rgb, diff_threshold=self.bg_diff_spin.value()
            )
        return segment_hand_rgb(
            frame,
            hsv_lower=(
                self._rgb_hsv_lower["h"],
                self._rgb_hsv_lower["s"],
                self._rgb_hsv_lower["v"],
            ),
            hsv_upper=(
                self._rgb_hsv_upper["h"],
                self._rgb_hsv_upper["s"],
                self._rgb_hsv_upper["v"],
            ),
        )

    def _segment_nir(self, frame: np.ndarray):
        if self._bg_nir is not None and self._bg_nir.shape[:2] == frame.shape[:2]:
            return segment_hand_from_background(
                frame, self._bg_nir, diff_threshold=self.bg_diff_spin.value()
            )
        return segment_hand_nir(frame)

    def _capture_background(self):
        if self._last_frame_rgb is None and self._last_frame_nir is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Hintergrund",
                "Kein Bild verfügbar. Bitte Live starten und kurz warten.",
            )
            return
        if self._last_frame_rgb is not None:
            self._bg_rgb = np.ascontiguousarray(self._last_frame_rgb).copy()
        if self._last_frame_nir is not None:
            self._bg_nir = np.ascontiguousarray(self._last_frame_nir).copy()
        self._refresh_bg_status()

    def _clear_background(self):
        self._bg_rgb = None
        self._bg_nir = None
        self._refresh_bg_status()
        self._refresh_rgb_views()

    def _refresh_bg_status(self):
        parts = []
        if self._bg_rgb is not None:
            parts.append("RGB")
        if self._bg_nir is not None:
            parts.append("NIR")
        if parts:
            self.bg_status_label.setText("Hintergrund: " + "+".join(parts))
        else:
            self.bg_status_label.setText("Hintergrund: —")
        self._update_rgb_hsv_controls_enabled()

    @staticmethod
    def _set_label_image(label: QtWidgets.QLabel, frame: np.ndarray, crop=(0, 0, 0, 0)):
        """
        Convert to QPixmap, crop, scale, and display.
        Frames arrive already oriented (180° applied in CameraWorker).

        Parameters
        ----------
        label : QLabel
            Target label for displaying the image.
        frame : ndarray
            Image data from the camera.
        crop : tuple of int
            (left, right, top, bottom) pixels to remove from each side.
        """
        left, right, top, bottom = crop

        if frame.size == 0:
            return

        pix = QtGui.QPixmap.fromImage(_numpy_to_qimage(frame))

        # Crop
        pw, ph = pix.width(), pix.height()
        if left or right or top or bottom:
            left = min(left, pw - 1)
            right = min(right, pw - 1)
            top = min(top, ph - 1)
            bottom = min(bottom, ph - 1)
            cw = pw - left - right
            ch = ph - top - bottom
            if cw > 0 and ch > 0:
                pix = pix.copy(int(left), int(top), int(cw), int(ch))

        # Scale to fit label
        pix = pix.scaled(
            label.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation
        )

        label.setPixmap(pix)

    @staticmethod
    def _set_label_rgb(label: QtWidgets.QLabel, rgb: np.ndarray):
        """Display an already-cropped RGB uint8 image scaled to the label."""
        if rgb.size == 0:
            return
        pix = QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb))
        pix = pix.scaled(
            label.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        label.setPixmap(pix)

    def _projector_source_is_rgb(self) -> bool:
        return self.projector_source_combo.currentIndex() == 1

    def _update_projector_window_title(self):
        w = self._projector_window
        if w is None:
            return
        w.setWindowTitle(
            "Projektor: Hand-Maske (RGB)"
            if self._projector_source_is_rgb()
            else "Projektor: Hand-Maske (NIR)"
        )

    def _on_projector_source_changed(self, _index: int):
        self._update_projector_window_title()

    def _update_projector_margin_value_label(self):
        v = self.projector_left_margin_slider.value()
        self.projector_left_margin_value_label.setText(f"{v} px")

    def _apply_projector_left_margin(self):
        if self._projector_window is None:
            return
        self._projector_window.set_left_margin_px(self.projector_left_margin_slider.value())

    def _on_projector_left_margin_changed(self, _value: int):
        self._update_projector_margin_value_label()
        self._apply_projector_left_margin()

    def _show_projector_fullscreen_on_configured_screen(self):
        """Place the projector window on the chosen monitor and make it fullscreen."""
        w = self._projector_window
        if w is None:
            return
        screens = QtGui.QGuiApplication.screens()
        if screens:
            idx = min(max(0, PROJECTOR_SCREEN_INDEX), len(screens) - 1)
            w.setGeometry(screens[idx].geometry())
        self._apply_projector_left_margin()
        w.showFullScreen()
        w.raise_()
        w.activateWindow()

    def _on_projector_toggled(self, checked: bool):
        if checked:
            if self._projector_window is None:
                w = ProjectorOverlayWindow()
                w._owner = self
                self._projector_window = w
            self._update_projector_window_title()
            self._show_projector_fullscreen_on_configured_screen()
        else:
            if self._projector_window is not None:
                self._projector_window.hide()

    def _on_projector_window_closed(self):
        """User closed the projector window with the title-bar [X]."""
        self.projector_overlay_button.blockSignals(True)
        self.projector_overlay_button.setChecked(False)
        self.projector_overlay_button.blockSignals(False)
        self._projector_window = None

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------
    def show_error(self, msg):
        """Display an error message dialog."""
        QtWidgets.QMessageBox.critical(self, "Fehler", msg)

    # ------------------------------------------------------------------
    # Clean shutdown
    # ------------------------------------------------------------------
    def closeEvent(self, event):
        """
        Ensure proper shutdown of camera threads and the camera manager
        when the application window is closed.
        """
        try:
            self.cam_thread1.stop_record()
            self.cam_thread2.stop_record()

            self.cam_thread1.stop_live()
            self.cam_thread2.stop_live()

            # Wait for worker threads to finish
            self.cam_thread1.wait(2000)
            self.cam_thread2.wait(2000)

        except Exception as e:
            print(f"[APP] closeEvent: {e}")

        if self._projector_window is not None:
            self._projector_window.close()
            self._projector_window = None

        # Destroy camera manager
        try:
            import mycam
            mycam.destroy_cam_manager(self.cam_manager)
            print("[APP] CamManager destroyed.")
        except Exception as e:
            print(f"[APP] destroy_cam_manager: {e}")

        event.accept()