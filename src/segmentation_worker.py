"""
Hand segmentation + preview compositing off the GUI thread.

Aligns with the layered architecture: GUI shows results; this module is part of
the image-processing pipeline (segmentation + blend for live preview).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from PyQt5.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot

from camera_calibration import CropRect, apply_crop
from hand_segmentation import (
    HandSegmentationResult,
    blend_overlay_rgb,
    blend_rgb_mask_on_nir,
    mask_preview_rgb,
    segment_hand_from_background,
)


class HandSegmentationWorker(QObject):
    """
    Runs OpenCV segmentation and preview blending on a dedicated thread.

    Uses a short timer to coalesce work; latest RGB/NIR frames overwrite pending
    state so the queue cannot grow without bound.
    """

    # Full-frame RGB label image (cropped to crop1), uint8 RGB
    rgb_preview_ready = pyqtSignal(np.ndarray)
    # Projector-only RGB preview (cropped mask visualization); empty array = skip
    projector_preview_ready = pyqtSignal(np.ndarray)
    # NIR label image (cropped to crop2), uint8 RGB
    nir_preview_ready = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._timer = QTimer()
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._on_tick)

        self._rgb_pending: Optional[np.ndarray] = None
        self._meta_rgb: Optional[Dict[str, Any]] = None
        self._nir_pending: Optional[np.ndarray] = None
        self._nir_pending_meta: Optional[Dict[str, Any]] = None

        self._last_nir_frame: Optional[np.ndarray] = None
        self._last_mask_cropped: Optional[np.ndarray] = None
        self._last_crop2: Dict[str, int] = {}

    @pyqtSlot()
    def start(self):
        self._timer.start()

    @pyqtSlot()
    def stop(self):
        self._timer.stop()
        self._rgb_pending = None
        self._meta_rgb = None
        self._nir_pending = None
        self._nir_pending_meta = None

    @pyqtSlot(np.ndarray, object)
    def enqueue_rgb(self, frame: np.ndarray, meta: object):
        """GUI thread: latest RGB frame + metadata snapshot (dict)."""
        self._rgb_pending = np.ascontiguousarray(frame).copy()
        self._meta_rgb = meta if isinstance(meta, dict) else {}

    @pyqtSlot(np.ndarray, object)
    def enqueue_nir(self, frame: np.ndarray, meta: object):
        """GUI thread: latest NIR frame + metadata (crop2 dict)."""
        self._nir_pending = np.ascontiguousarray(frame).copy()
        self._nir_pending_meta = meta if isinstance(meta, dict) else {}

    @pyqtSlot()
    def clear_mask_state(self):
        """After background cleared, drop cached mask so NIR falls back to raw."""
        self._last_mask_cropped = None

    def _on_tick(self):
        if self._nir_pending is not None:
            self._last_nir_frame = self._nir_pending
            m = self._nir_pending_meta
            if isinstance(m, dict):
                c2 = m.get("crop2")
                if isinstance(c2, dict) and c2:
                    self._last_crop2 = {k: int(v) for k, v in c2.items()}
            self._nir_pending = None
            self._nir_pending_meta = None

        if self._rgb_pending is not None and self._meta_rgb is not None:
            frame = self._rgb_pending
            meta = self._meta_rgb
            self._rgb_pending = None
            self._meta_rgb = None
            try:
                self._process_rgb(frame, meta)
            except Exception as e:
                self.error_occurred.emit(f"segmentation RGB: {e}")

        self._maybe_emit_nir()

    def _process_rgb(self, frame: np.ndarray, meta: Dict[str, Any]):
        c2 = meta.get("crop2")
        if isinstance(c2, dict) and c2:
            self._last_crop2 = {k: int(v) for k, v in c2.items()}

        crop1 = meta.get("crop1") or {}
        crop_rect = CropRect.from_dict(crop1)
        need_mask = bool(meta.get("need_mask", True))
        overlay = bool(meta.get("overlay", False))
        projector = bool(meta.get("projector", False))

        rgb_mask_cropped: Optional[np.ndarray] = None
        if need_mask:
            seg = self._segment_rgb(
                frame,
                meta.get("bg_rgb"),
                int(meta.get("diff_threshold", 15)),
            )
            fr, _ = apply_crop(frame, crop_rect)
            rgb_mask_cropped, _ = apply_crop(seg.mask, crop_rect)
            self._last_mask_cropped = (
                np.ascontiguousarray(rgb_mask_cropped) if rgb_mask_cropped is not None else None
            )
        else:
            self._last_mask_cropped = None
            fr, _ = apply_crop(frame, crop_rect)

        # label1
        if need_mask and rgb_mask_cropped is not None and overlay and fr.ndim == 3 and fr.shape[2] == 3:
            out = blend_overlay_rgb(fr, rgb_mask_cropped)
        else:
            out = fr

        if out.size > 0:
            self.rgb_preview_ready.emit(np.ascontiguousarray(out))

        if projector and rgb_mask_cropped is not None and rgb_mask_cropped.size > 0:
            self.projector_preview_ready.emit(mask_preview_rgb(rgb_mask_cropped))
        else:
            self.projector_preview_ready.emit(np.array([], dtype=np.uint8))

    def _maybe_emit_nir(self):
        if self._last_nir_frame is None:
            return
        crop_rect = CropRect.from_dict(self._last_crop2)
        frame = self._last_nir_frame
        try:
            fr, _ = apply_crop(frame, crop_rect)
            if fr.size == 0:
                return
            if self._last_mask_cropped is None:
                self._emit_nir_raw(fr)
                return
            fh, fw = int(fr.shape[0]), int(fr.shape[1])
            blended = blend_rgb_mask_on_nir(
                fr,
                self._last_mask_cropped,
                fh,
                fw,
                0,
            )
            self.nir_preview_ready.emit(np.ascontiguousarray(blended))
        except Exception as e:
            self.error_occurred.emit(f"segmentation NIR: {e}")

    def _emit_nir_raw(self, fr: np.ndarray):
        """Show cropped NIR without mask (same as previous GUI path)."""
        if fr.ndim == 2:
            vis = np.stack([fr, fr, fr], axis=-1)
        else:
            vis = fr
        self.nir_preview_ready.emit(np.ascontiguousarray(vis))

    @staticmethod
    def _segment_rgb(
        frame: np.ndarray,
        background: Optional[np.ndarray],
        diff_threshold: int,
    ) -> HandSegmentationResult:
        if background is not None and background.shape[:2] == frame.shape[:2]:
            return segment_hand_from_background(
                frame, background, diff_threshold=diff_threshold
            )
        h, w = frame.shape[:2]
        return HandSegmentationResult(mask=np.zeros((h, w), dtype=np.uint8), contour=None)
