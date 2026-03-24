"""
Hand segmentation + preview compositing off the GUI thread.

Mask is computed only from the current RGB frame and the stored background.
GUI passes latest frames via publish_* (mutex + dirty flags) — no per-frame
queued slot backlog, so memory stays bounded.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from PyQt5.QtCore import QObject, QMutex, QMutexLocker, QTimer, pyqtSignal, pyqtSlot

from camera_calibration import CropRect, apply_crop
from hand_segmentation import (
    blend_overlay_rgb,
    blend_rgb_mask_on_nir,
    mask_preview_rgb,
    segment_hand_from_background,
)


class HandSegmentationWorker(QObject):
    """
    Runs OpenCV segmentation and preview blending on a dedicated thread.

    Call publish_rgb / publish_nir / set_background from the GUI thread only;
    they use a mutex and replace the latest buffer (no Qt queued events per frame).
    """

    rgb_preview_ready = pyqtSignal(np.ndarray)
    projector_preview_ready = pyqtSignal(np.ndarray)
    nir_preview_ready = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._on_tick)

        self._lock = QMutex()

        # Background model (RGB): set once when user captures background.
        self._bg_rgb: Optional[np.ndarray] = None

        # Latest frames from GUI (full sensor, same space as bg).
        self._latest_rgb: Optional[np.ndarray] = None
        self._meta_rgb: Dict[str, Any] = {}
        self._rgb_dirty = False

        self._latest_nir: Optional[np.ndarray] = None
        self._meta_nir: Dict[str, Any] = {}
        self._nir_dirty = False

        self._last_nir_frame: Optional[np.ndarray] = None
        self._last_mask_cropped: Optional[np.ndarray] = None
        self._last_crop2: Dict[str, int] = {}

    @pyqtSlot()
    def start(self):
        self._timer.start()

    @pyqtSlot()
    def stop(self):
        self._timer.stop()
        with QMutexLocker(self._lock):
            self._latest_rgb = None
            self._meta_rgb = {}
            self._latest_nir = None
            self._meta_nir = {}
            self._rgb_dirty = False
            self._nir_dirty = False

    # --- Called from GUI thread (mutex-protected; not QObject slots) ---

    def publish_rgb(self, frame: np.ndarray, meta: Dict[str, Any]) -> None:
        with QMutexLocker(self._lock):
            self._latest_rgb = np.ascontiguousarray(frame).copy()
            self._meta_rgb = dict(meta)
            self._rgb_dirty = True

    def publish_nir(self, frame: np.ndarray, meta: Dict[str, Any]) -> None:
        with QMutexLocker(self._lock):
            self._latest_nir = np.ascontiguousarray(frame).copy()
            self._meta_nir = dict(meta)
            c2 = self._meta_nir.get("crop2")
            if isinstance(c2, dict) and c2:
                self._last_crop2 = {k: int(v) for k, v in c2.items()}
            self._nir_dirty = True

    def set_background(self, bg_rgb: np.ndarray) -> None:
        """Replace background used for segmentation (full-frame RGB)."""
        with QMutexLocker(self._lock):
            self._bg_rgb = np.ascontiguousarray(bg_rgb).copy()

    def clear_background(self) -> None:
        with QMutexLocker(self._lock):
            self._bg_rgb = None
        self._last_mask_cropped = None

    def _on_tick(self):
        meta_rgb: Optional[Dict[str, Any]] = None
        rgb: Optional[np.ndarray] = None
        with QMutexLocker(self._lock):
            if self._rgb_dirty:
                rgb = self._latest_rgb
                meta_rgb = dict(self._meta_rgb)
                self._rgb_dirty = False
            if self._nir_dirty:
                self._last_nir_frame = self._latest_nir
                self._nir_dirty = False

        if rgb is not None and meta_rgb is not None:
            try:
                self._process_rgb(rgb, meta_rgb)
            except Exception as e:
                self.error_occurred.emit(f"segmentation RGB: {e}")

        self._maybe_emit_nir()

    def _process_rgb(self, frame: np.ndarray, meta: Dict[str, Any]):
        c2 = meta.get("crop2")
        if isinstance(c2, dict) and c2:
            self._last_crop2 = {k: int(v) for k, v in c2.items()}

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
            self._last_mask_cropped = (
                np.ascontiguousarray(rgb_mask_cropped)
                if rgb_mask_cropped is not None
                else None
            )
        else:
            self._last_mask_cropped = None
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
        if fr.ndim == 2:
            vis = np.stack([fr, fr, fr], axis=-1)
        else:
            vis = fr
        self.nir_preview_ready.emit(np.ascontiguousarray(vis))
