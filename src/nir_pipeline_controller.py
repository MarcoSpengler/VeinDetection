"""NIR vein pipeline orchestration: hand mask from RGB, kwargs from the GUI, worker jobs.

Bridges the main camera GUI to :py:func:`hand_segmentation.segment_hand_from_background`,
:py:func:`camera_calibration.apply_crop`, and the threaded NIR processing worker via Qt
signals. Debounces processed-preview updates with a single-shot timer.
"""

from __future__ import annotations

import numpy as np

from PyQt5 import QtCore

from camera_calibration import CropRect, apply_crop
from hand_segmentation import segment_hand_from_background


class NirPipelineController:
    """Snapshot NIR crop and RGB-derived hand mask, build pipeline kwargs, emit worker jobs.

    Owns the debounced single-shot ``QTimer`` (220 ms) used before emitting a processed
    NIR preview request. The ``app`` argument is the main camera GUI widget (``CameraApp``).
    """

    def __init__(self, app) -> None:
        """
        :param app: Main camera application instance :py:class:`camera_app.CameraApp`.
        """
        self.app = app
        self.app._nir_preview_timer = QtCore.QTimer(self.app)
        self.app._nir_preview_timer.setSingleShot(True)
        self.app._nir_preview_timer.setInterval(220)
        self.app._nir_preview_timer.timeout.connect(self.emit_nir_pipeline_job)

    def rgb_hand_mask_for_nir_preprocess(
        self,
        nir_hw: tuple,
        rgb_frame=None,
        *,
        freeze_rgb: bool = False,
    ) -> np.ndarray:
        """Build a hand mask in **crop-1 RGB space**, sized to the NIR crop ``(H, W)``.

        Segments the visible camera frame against the stored empty-scene background,
        crops with ``crop1``, and returns a contiguous ``uint8`` mask. If RGB or
        background is missing or shapes disagree, returns an all-255 mask (no masking).

        :param nir_hw: Target ``(height, width)`` for the returned mask (NIR crop size).
        :type nir_hw: tuple
        :param rgb_frame: Optional RGB frame; if ``None`` and ``freeze_rgb=False``,
            the app's last RGB frame is used.
        :type rgb_frame: numpy.ndarray or None, optional
        :param freeze_rgb: If true, ``rgb_frame`` must be supplied (frozen snapshot).
        :type freeze_rgb: bool, optional

        :returns: Single-channel ``uint8`` mask, shape ``(h, w)`` matching ``nir_hw``.
        :rtype: numpy.ndarray
        """
        h, w = int(nir_hw[0]), int(nir_hw[1])
        if freeze_rgb:
            rgb_src = rgb_frame
        else:
            rgb_src = rgb_frame if rgb_frame is not None else self.app._last_frame_rgb

        if rgb_src is None or self.app._bg_rgb is None or rgb_src.shape[:2] != self.app._bg_rgb.shape[:2]:
            return np.full((h, w), 255, dtype=np.uint8)
        seg = segment_hand_from_background(
            np.ascontiguousarray(rgb_src),
            np.ascontiguousarray(self.app._bg_rgb),
            diff_threshold=int(self.app.bg_diff_spin.value()),
        )
        crop_rect = CropRect.from_dict(self.app._crop1)
        rgb_mask_cropped, _ = apply_crop(seg.mask, crop_rect)

        if rgb_mask_cropped is None or rgb_mask_cropped.size == 0:
            return np.full((h, w), 255, dtype=np.uint8)
        return np.ascontiguousarray(rgb_mask_cropped)

    def nir_pipeline_kwargs(self) -> dict:
        """
        Collect NIR processing parameters from GUI spin boxes.

        Keys match :py:func:`processing_pipeline.process_images` keyword arguments.

        :returns: Keyword arguments for the vein pipeline worker.
        :rtype: dict
        """
        return {
            "min_sigma": int(self.app.nir_frangi_sigma_min_spin.value()),
            "max_sigma": int(self.app.nir_frangi_sigma_max_spin.value()),
            "frangi_alpha": float(self.app.nir_filter_alpha_spin.value()),
            "frangi_beta": float(self.app.nir_filter_beta_spin.value()),
            "frangi_gamma": float(self.app.nir_filter_gamma_spin.value()),
            "vein_threshold": float(self.app.nir_vein_threshold_spin.value()),
            "hair_threshold": float(self.app.nir_hair_threshold_spin.value()),
            "clahe_clip_limit": int(self.app.nir_clip_spin.value()),
            "clahe_grid_size": int(self.app.nir_grid_spin.value()),
            "first_gauss_kernel_size": int(self.app.nir_gauss_spin.value()),
            "first_gauss_std": float(self.app.nir_gauss_std_spin.value()),
            "second_gauss_kernel_size": int(self.app.nir_second_gauss_spin.value()),
            "second_gauss_std": float(self.app.nir_second_gauss_std_spin.value()),
            "morph_close_kernel_size": int(self.app.nir_morph_close_spin.value()),
            "vein_bin_close_size": int(self.app.nir_vein_bin_close_spin.value()),
            "vein_open_kernel_size": int(self.app.nir_vein_open_spin.value()),
            "vein_min_component_area": int(self.app.nir_vein_min_area_spin.value()),
        }

    def snapshot_nir_pipeline_inputs(
        self,
        *,
        allow_suppressed: bool = False,
        nir_full_frame: np.ndarray | None = None,
        rgb_full_frame: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict] | None:
        """
        Crop NIR with ``crop2``, compute RGB hand mask, return inputs for the worker.

        Updates ``app._latest_nir_hand_mask_cropped`` on success. May return ``None``
        during init, on empty crop, hand-mask failure, or when the projector is
        waiting for foreground (unless ``allow_suppressed``).

        :param allow_suppressed: If true, skip the "initialization not done" gate and
            allow running while the projector ROI is suppressed.
        :type allow_suppressed: bool, optional
        :param nir_full_frame: Full NIR frame; default is the app's last NIR frame.
        :type nir_full_frame: numpy.ndarray or None, optional
        :param rgb_full_frame: Full RGB frame; default is the app's last RGB frame.
        :type rgb_full_frame: numpy.ndarray or None, optional

        :returns: ``(nir_crop_u8, mask, kwargs)`` with 2D ``uint8`` NIR crop and mask,
            or ``None`` if inputs are unavailable or suppressed.
        :rtype: tuple[numpy.ndarray, numpy.ndarray, dict] or None
        """
        if (not self.app._initialization_done) and (not allow_suppressed):
            return None
        nir_src = self.app._last_frame_nir if nir_full_frame is None else nir_full_frame
        rgb_src = self.app._last_frame_rgb if rgb_full_frame is None else rgb_full_frame
        if nir_src is None:
            return None
        c = self.app._crop2
        crop_tuple = (c["left"], c["right"], c["top"], c["bottom"])
        cropped = self.app._crop_nir_frame(nir_src, crop_tuple)
        if cropped.size == 0:
            return None
        try:
            mask = self.rgb_hand_mask_for_nir_preprocess(
                cropped.shape[:2],
                rgb_frame=rgb_src,
                freeze_rgb=False,
            )
            self.app._latest_nir_hand_mask_cropped = np.ascontiguousarray(mask).copy()
        except Exception as e:
            print(f"[NIR] hand mask: {e}")
            return None
        if self.app._suppress_projector_until_foreground and not allow_suppressed:
            if self.app._initialization_in_progress:
                self.app._projector_controller.clear_projector_overlay()
            else:
                self.app._projector_controller.show_projector_white_roi()
            return None
        nir_u8 = np.ascontiguousarray(cropped)
        if nir_u8.ndim == 3:
            nir_u8 = np.ascontiguousarray(nir_u8[:, :, 0])
        return nir_u8, mask, self.nir_pipeline_kwargs()

    def emit_nir_pipeline_job(self) -> None:
        """If not busy, snapshot inputs and emit ``_request_nir_pipeline`` to the worker.

        If a job is already running, sets ``_nir_rerun_pending`` instead of stacking jobs.
        """
        if self.app._nir_pipeline_busy:
            self.app._nir_rerun_pending = True
            return
        snap = self.snapshot_nir_pipeline_inputs()
        if snap is None:
            return
        nir_u8, mask, kwargs = snap
        self.app._nir_pipeline_busy = True
        self.app._request_nir_pipeline.emit(
            np.ascontiguousarray(nir_u8),
            np.ascontiguousarray(mask),
            dict(kwargs),
        )

    def on_nir_preview_ready(self, vis: np.ndarray) -> None:
        """Handle a finished processed NIR frame: clear busy state, update UI, projector.

        Clears ``_nir_rerun_pending`` and runs another job if a rerun was requested
        while the worker was busy.

        :param vis: Processed visualization (RGB or BGR as used by the app label).
        :type vis: numpy.ndarray
        """
        self.app._nir_pipeline_busy = False
        self.app._set_label_nir(self.app.label_nir_proc, vis)
        self.app._projector_controller.on_nir_pipeline_done()
        if self.app._nir_rerun_pending:
            self.app._nir_rerun_pending = False
            self.emit_nir_pipeline_job()

    def on_nir_preview_error(self, msg: str) -> None:
        """Handle worker failure: log, clear busy/debug state, notify projector.

        May trigger a pending rerun like :meth:`on_nir_preview_ready`.

        :param msg: Error description from the worker.
        :type msg: str
        """
        print(f"[NIR pipeline] {msg}")
        self.app._nir_pipeline_busy = False
        self.app._debug_active_idx = None
        self.app._projector_controller.on_nir_pipeline_done()
        if self.app._nir_rerun_pending:
            self.app._nir_rerun_pending = False
            self.emit_nir_pipeline_job()

    def schedule_processed_nir_preview(self) -> None:
        """Debounce a processed NIR preview (no-op if projector overlay is on or no NIR)."""
        if self.app.projector_overlay_button.isChecked():
            return
        if self.app._last_frame_nir is None:
            return
        self.app._nir_preview_timer.stop()
        self.app._nir_preview_timer.start(220)

    def refresh_nir_preview(self) -> None:
        """Refresh the raw NIR label and schedule a debounced processed preview."""
        self.app._update_nir_raw_preview()
        self.schedule_processed_nir_preview()

    def clear_processed_preview(self) -> None:
        """Reset pipeline busy/rerun flags and clear the processed NIR label and projector overlay."""
        self.app._nir_rerun_pending = False
        self.app._nir_pipeline_busy = False
        self.app.label_nir_proc.clear()
        self.app.label_nir_proc.setText("Kein verarbeitetes Bild")
        self.app._projector_controller.clear_projector_overlay()
