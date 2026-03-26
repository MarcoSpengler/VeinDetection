"""
Hand segmentation + RGB preview / projector off the GUI thread.

Mask is computed only from the current RGB frame and the stored background.
NIR is displayed separately in the GUI (no RGB mask overlay on NIR for now).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from PyQt5.QtCore import QObject, QMutex, QMutexLocker, QTimer, pyqtSignal, pyqtSlot

from camera_calibration import CropRect, apply_crop
from hand_segmentation import blend_overlay_rgb, mask_preview_rgb, segment_hand_from_background


class HandSegmentationWorker(QObject):
    """
    Runs OpenCV segmentation for RGB preview + projector.

    Call publish_rgb / set_background / clear_background from the GUI thread only;
    they use a mutex and replace the latest buffer (no Qt queued events per frame).
    """

    rgb_preview_ready = pyqtSignal(np.ndarray)
    projector_preview_ready = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        """
        :param parent: Optional Qt parent object.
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
        """Start periodic worker ticks."""
        self._timer.start()

    @pyqtSlot()
    def stop(self) -> None:
        """Stop worker ticks and clear latest buffered RGB frame."""
        self._timer.stop()
        with QMutexLocker(self._lock):
            self._latest_rgb = None
            self._meta_rgb = {}
            self._rgb_dirty = False

    def publish_rgb(self, frame: np.ndarray, meta: Dict[str, Any]) -> None:
        """Publish latest RGB frame and metadata (replace-buffer strategy)."""
        with QMutexLocker(self._lock):
            self._latest_rgb = np.ascontiguousarray(frame).copy()
            self._meta_rgb = dict(meta)
            self._rgb_dirty = True

    def set_background(self, bg_rgb: np.ndarray) -> None:
        """Set background frame used for RGB absdiff segmentation."""
        with QMutexLocker(self._lock):
            self._bg_rgb = np.ascontiguousarray(bg_rgb).copy()

    def clear_background(self) -> None:
        """Clear background so segmentation falls back to plain cropped preview."""
        with QMutexLocker(self._lock):
            self._bg_rgb = None

    def _on_tick(self) -> None:
        """Process newest pending RGB buffer, if any."""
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
        """Run segmentation/crop/overlay path for one RGB frame.

        Emits ``rgb_preview_ready`` and optionally ``projector_preview_ready``.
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

        if (
            overlay
            and rgb_mask_cropped is not None
            and fr.ndim == 3
            and fr.shape[2] == 3
        ):
            out = blend_overlay_rgb(fr, rgb_mask_cropped)
        else:
            out = fr

        if out.size > 0:
            self.rgb_preview_ready.emit(np.ascontiguousarray(out))

        if (
            projector
            and rgb_mask_cropped is not None
            and rgb_mask_cropped.size > 0
        ):
            self.projector_preview_ready.emit(mask_preview_rgb(rgb_mask_cropped))
