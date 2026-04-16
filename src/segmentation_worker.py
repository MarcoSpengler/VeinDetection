"""
Hand segmentation + RGB preview / projector off the GUI thread.

Mask is computed only from the current RGB frame and the stored background.
NIR is displayed separately in the GUI (no RGB mask overlay on NIR for now).

The GUI thread feeds frames via :py:meth:`HandSegmentationWorker.publish_rgb` and
background via :py:meth:`HandSegmentationWorker.set_background`. A short-interval
:class:`PyQt5.QtCore.QTimer` runs :py:meth:`HandSegmentationWorker._on_tick` on the
worker’s thread to process the latest buffered frame.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from PyQt5.QtCore import QObject, QMutex, QMutexLocker, QTimer, pyqtSignal, pyqtSlot

from camera_calibration import CropRect, apply_crop
from hand_segmentation import blend_overlay_rgb, mask_preview_rgb, segment_hand_from_background


class HandSegmentationWorker(QObject):
    """
    Run hand segmentation for RGB preview and optional projector output off the GUI thread.

    Call :py:meth:`publish_rgb` and :py:meth:`set_background` from the **GUI thread** only.
    They guard shared state with a mutex and replace the latest buffer (no queued
    delivery per frame).

    **Signals**

    ``rgb_preview_ready`` (:class:`PyQt5.QtCore.pyqtSignal`)
        Emits the RGB preview image to display (cropped, optionally with mask overlay),
        ``dtype`` ``uint8``, shape ``(H, W, 3)``.

    ``projector_preview_ready`` (:class:`PyQt5.QtCore.pyqtSignal`)
        Emits a single-channel mask image for projection when ``projector`` is enabled
        in metadata (see :py:meth:`_process_rgb`).

    ``error_occurred`` (:class:`PyQt5.QtCore.pyqtSignal`)
        Emits a human-readable error string if processing raises.
    """

    rgb_preview_ready = pyqtSignal(np.ndarray)
    projector_preview_ready = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        """
        :param parent: Optional Qt parent ``QObject``.
        :type parent: PyQt5.QtCore.QObject or None
        """
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._on_tick)

        self._lock = QMutex()

        self._bg_rgb: Optional[np.ndarray] = None

        self._latest_rgb: Optional[np.ndarray] = None
        self._meta_rgb: Dict[str, Any] = {}
        self._rgb_dirty = False

    @pyqtSlot()
    def start(self) -> None:
        """
        Start the internal :class:`PyQt5.QtCore.QTimer` (15 ms) that drives processing.
        """
        self._timer.start()

    @pyqtSlot()
    def stop(self) -> None:
        """
        Stop the timer and clear the latest RGB buffer and metadata under the mutex.
        """
        self._timer.stop()
        with QMutexLocker(self._lock):
            self._latest_rgb = None
            self._meta_rgb = {}
            self._rgb_dirty = False

    def publish_rgb(self, frame: np.ndarray, meta: Dict[str, Any]) -> None:
        """
        Store the newest RGB frame and per-frame metadata for the next timer tick.

        Replaces any previous pending frame. Must be called from the GUI thread.

        ``meta`` typically includes ``crop1`` (dict for :py:class:`camera_calibration.CropRect`),
        ``overlay`` (bool), ``projector`` (bool), and ``diff_threshold`` (int).

        :param frame: Full RGB image, shape ``(H, W, 3)``, ``uint8``.
        :type frame: numpy.ndarray

        :param meta: Controls crop, overlay, projector, and segmentation threshold.
        :type meta: dict[str, Any]
        """
        with QMutexLocker(self._lock):
            self._latest_rgb = np.ascontiguousarray(frame).copy()
            self._meta_rgb = dict(meta)
            self._rgb_dirty = True

    def set_background(self, bg_rgb: np.ndarray) -> None:
        """
        Set the empty-scene background used by :py:func:`hand_segmentation.segment_hand_from_background`.

        Must match the live frame size when ``publish_rgb`` runs. Call from the GUI thread.

        :param bg_rgb: Background RGB image, same shape as incoming frames.
        :type bg_rgb: numpy.ndarray
        """
        with QMutexLocker(self._lock):
            self._bg_rgb = np.ascontiguousarray(bg_rgb).copy()

    def _on_tick(self) -> None:
        """
        Timer callback: if a new RGB buffer was published, run :py:meth:`_process_rgb`.

        Swallows processing errors and emits ``error_occurred`` instead.
        """
        meta_rgb: Optional[Dict[str, Any]] = None
        rgb: Optional[np.ndarray] = None
        with QMutexLocker(self._lock):
            if self._rgb_dirty:
                rgb = self._latest_rgb
                meta_rgb = dict(self._meta_rgb)
                self._rgb_dirty = False

        if rgb is not None and meta_rgb is not None:
            try:
                self._process_rgb(rgb, meta_rgb)
            except Exception as e:
                self.error_occurred.emit(f"segmentation RGB: {e}")

    def _process_rgb(self, frame: np.ndarray, meta: Dict[str, Any]) -> None:
        """
        Segment the hand, crop with ``crop1``, optionally blend overlay, emit previews.

        If ``meta["overlay"]`` is true and a mask exists, blends via
        :py:func:`hand_segmentation.blend_overlay_rgb`. If ``meta["projector"]`` is true
        and a mask exists, emits ``projector_preview_ready`` with
        :py:func:`hand_segmentation.mask_preview_rgb`.

        Always emits ``rgb_preview_ready`` when the cropped output is non-empty.

        :param frame: Full RGB frame (same coordinate space as ``set_background``).
        :type frame: numpy.ndarray

        :param meta: Must supply ``crop1`` dict keys as for the GUI; optional ``overlay``,
            ``projector``, ``diff_threshold``.
        :type meta: dict[str, Any]
        """
        crop1 = meta.get("crop1") or {}
        crop_rect = CropRect.from_dict(crop1)
        overlay = bool(meta.get("overlay", False))
        projector = bool(meta.get("projector", False))
        diff_threshold = int(meta.get("diff_threshold", 15))

        with QMutexLocker(self._lock):
            bg = self._bg_rgb

        rgb_mask_cropped: Optional[np.ndarray] = None
        if bg is not None and bg.shape[:2] == frame.shape[:2]:
            seg = segment_hand_from_background(
                frame, bg, diff_threshold=diff_threshold
            )
            fr, _ = apply_crop(frame, crop_rect)
            rgb_mask_cropped, _ = apply_crop(seg.mask, crop_rect)
            if rgb_mask_cropped is not None:
                rgb_mask_cropped = np.ascontiguousarray(rgb_mask_cropped)
        else:
            fr, _ = apply_crop(frame, crop_rect)

        if overlay and rgb_mask_cropped is not None and fr.ndim == 3 and fr.shape[2] == 3:
            out = blend_overlay_rgb(fr, rgb_mask_cropped)
        else:
            out = fr

        if out.size > 0:
            self.rgb_preview_ready.emit(np.ascontiguousarray(out))

        if projector and rgb_mask_cropped is not None and rgb_mask_cropped.size > 0:
            self.projector_preview_ready.emit(mask_preview_rgb(rgb_mask_cropped))
