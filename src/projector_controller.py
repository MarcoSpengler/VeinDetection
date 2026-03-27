"""Projector overlay lifecycle and white-phase synchronization with NIR processing.

The controller alternates between a short white ROI phase (for stable frame capture)
and displaying the latest projected vein mask frame.
"""

from __future__ import annotations

import time

import numpy as np
from PyQt5 import QtCore

from projector_window import ProjectorOverlayWindow, build_white_roi_frame


class ProjectorController:
    """Manage projector window state, white-phase cycle timing, and pipeline handoff."""

    def __init__(self, app) -> None:
        """
        :param app: Main camera application instance (``CameraApp``).
        """
        self.app = app
        self.app._projector_cycle_timer = QtCore.QTimer(self.app)
        self.app._projector_cycle_timer.setSingleShot(True)
        self.app._projector_cycle_timer.timeout.connect(self.start_projector_white_phase)

    def apply_projector_preview(self, rgb: np.ndarray) -> None:
        """
        Push an RGB preview frame to the projector window when overlay is active.
        :param rgb: RGB frame to preview.
        :type rgb: np.ndarray
        """
        if rgb.size == 0:
            return

        if (
            self.app.projector_overlay_button.isChecked()
            and self.app._projector_window is not None
            and not getattr(self.app, "_projector_startup_banner_active", False)
        ):
            self.app._projector_window.set_image_rgb(rgb)

    def on_projector_toggled(self, checked: bool) -> None:
        """
        Handle vein-projection toggle: create/show fullscreen window; when off, keep
        the window open with a static white ROI (no vein mask, no white/vein cycle).

        :param checked: True = show vein mask cycle; False = white screen only.
        :type checked: bool
        """
        if checked:
            if self.app._projector_window is None:
                w = ProjectorOverlayWindow()
                w._owner = self.app
                self.app._projector_window = w
            self.app._projector_window.set_vein_mask_title()
            self.app._projector_window.show_fullscreen_on_screen(
                self.app._projector_screen_index
            )
            self.app._projector_display_rgb = None
            self.app._projector_next_rgb = None
            if getattr(self.app, "_projector_startup_banner_active", False):
                self.app._projector_cycle_timer.stop()
                self.app._refresh_projector_startup_banner()
            else:
                self.ensure_projector_cycle_running()
        else:
            self.app._projector_cycle_timer.stop()
            self.app._projector_wait_for_processing = False
            self.app._projector_white_phase_active = False
            self.app._suppress_projector_until_foreground = False
            self.app._projector_display_rgb = None
            self.app._projector_next_rgb = None
            if self.app._projector_window is not None:
                self.app._projector_window.show_fullscreen_on_screen(
                    self.app._projector_screen_index
                )
                self.show_projector_white_roi()

    def ensure_projector_cycle_running(self) -> None:
        """
        Start a white phase if projector is active and no background capture is pending.
        """
        if (
            self.app.projector_overlay_button.isChecked()
            and self.app._projector_window is not None
            and not self.app._bg_capture_pending
            and not getattr(self.app, "_projector_startup_banner_active", False)
        ):
            self.start_projector_white_phase()

    def start_projector_white_phase(self) -> None:
        """Enter white phase, reset counters, show ROI, and schedule white-phase finish."""
        if not self.app.projector_overlay_button.isChecked() or self.app._projector_window is None:
            return
        if self.app._bg_capture_pending:
            self.show_projector_white_roi()
            return
        self.app._suppress_projector_until_foreground = True
        self.app._projector_white_phase_active = True
        self.app._projector_white_phase_started_at = time.monotonic()
        self.app._projector_white_rgb_frame = None
        self.app._projector_white_nir_frame = None
        self.app._projector_white_rgb_count = 0
        self.app._projector_white_nir_count = 0
        self.app._projector_white_rgb_accept_count = 0
        self.app._projector_white_nir_accept_count = 0
        self.show_projector_white_roi()
        QtCore.QTimer.singleShot(
            self.app._projector_cycle_white_ms, self.finish_projector_white_phase
        )

    def finish_projector_white_phase(self) -> None:
        """
        Finalize white phase and optionally launch NIR processing for this cycle.
        """
        if not self.app.projector_overlay_button.isChecked() or self.app._projector_window is None:
            return
        have_rgb = self.app._last_frame_rgb is None or (
            self.app._projector_white_rgb_accept_count >= self.app._projector_white_required_frames)
        have_nir = self.app._last_frame_nir is None or (
            self.app._projector_white_nir_accept_count >= self.app._projector_white_required_frames)
        elapsed_ms = int(
            (time.monotonic() - self.app._projector_white_phase_started_at) * 1000.0
        )
        if (
                not (have_rgb and have_nir)
        ) and elapsed_ms < self.app._projector_cycle_white_max_ms:
            QtCore.QTimer.singleShot(
                self.app._projector_white_extend_ms, self.finish_projector_white_phase
            )
            return
        self.app._suppress_projector_until_foreground = False
        self.app._projector_white_phase_active = False
        if self.app._projector_next_rgb is not None:
            self.app._projector_display_rgb = np.ascontiguousarray(
                self.app._projector_next_rgb
            )
            self.app._projector_next_rgb = None
        if self.app._projector_display_rgb is not None:
            self.app._projector_window.set_image_rgb(self.app._projector_display_rgb)

        self.app._projector_cycle_anchor_t = time.monotonic()
        launched_processing = False
        if not self.app._nir_pipeline_busy:
            snap = self.app._snapshot_nir_pipeline_inputs(
                allow_suppressed=True,
                nir_full_frame=self.app._projector_white_nir_frame,
                rgb_full_frame=self.app._projector_white_rgb_frame,
            )
            if snap is not None:
                nir_u8, mask, kwargs = snap
                self.app._nir_pipeline_busy = True
                launched_processing = True
                self.app._debug_cycle_idx += 1
                self.app._debug_active_idx = self.app._debug_cycle_idx
                self.app._debug_save_cycle_inputs(
                    self.app._debug_cycle_idx,
                    self.app._projector_white_rgb_frame,
                    nir_u8,
                )
                self.app._request_nir_pipeline.emit(
                    np.ascontiguousarray(nir_u8),
                    np.ascontiguousarray(mask),
                    dict(kwargs),
                )
        self.app._projector_wait_for_processing = launched_processing
        if not launched_processing:
            self.schedule_next_projector_white_phase()

    def schedule_next_projector_white_phase(self) -> None:
        """
        Schedule the next white phase, compensating for elapsed cycle time.
        """
        if not self.app.projector_overlay_button.isChecked() or self.app._projector_window is None:
            return
        elapsed_ms = int((time.monotonic() - self.app._projector_cycle_anchor_t) * 1000.0)
        wait_ms = max(0, int(self.app._projector_cycle_interval_ms) - elapsed_ms)
        self.app._projector_cycle_timer.stop()
        self.app._projector_cycle_timer.start(wait_ms)

    def on_projector_window_closed(self) -> None:
        """
        React to manual projector-window close and optionally auto-reopen.
        """
        self.app.projector_overlay_button.blockSignals(True)
        self.app.projector_overlay_button.setChecked(False)
        self.app.projector_overlay_button.blockSignals(False)
        self.app.sync_vein_projection_button_label()
        self.app._projector_window = None
        if not self.app._app_closing:

            def _reopen_projector() -> None:
                self.app.projector_overlay_button.setChecked(True)
                self.app.sync_vein_projection_button_label()

            QtCore.QTimer.singleShot(50, _reopen_projector)

    def show_projector_white_roi(self) -> None:
        """
        Render a white ROI (or full white fallback) on the projector window.
        """
        if self.app._projector_window is None:
            return
        if getattr(self.app, "_projector_startup_banner_active", False):
            return

        ov = self.app._overlap_homographies
        roi = ov.get("proj_roi_xywh") if isinstance(ov, dict) else None
        rgb = build_white_roi_frame(self.app._projector_window.width(), self.app._projector_window.height(), roi,)
        self.app._projector_window.set_image_rgb(rgb)

    def on_rgb_frame(self, frame_rgb: np.ndarray) -> None:
        """
        Capture latest RGB frame/counters during white phase.

        :param frame_rgb: Full RGB frame from camera stream.
        :type frame_rgb: numpy.ndarray
        """
        if self.app._projector_white_phase_active:
            self.app._projector_white_rgb_frame = frame_rgb.copy()
            self.app._projector_white_rgb_count += 1
            if self.app._projector_white_rgb_count > self.app._projector_white_skip_initial_frames:
                self.app._projector_white_rgb_accept_count += 1

    def on_nir_frame(self, frame_nir: np.ndarray) -> None:
        """Capture latest NIR frame/counters during white phase.

        :param frame_nir: Full NIR frame from camera stream.
        :type frame_nir: numpy.ndarray
        """
        if self.app._projector_white_phase_active:
            self.app._projector_white_nir_frame = frame_nir.copy()
            self.app._projector_white_nir_count += 1
            if self.app._projector_white_nir_count > self.app._projector_white_skip_initial_frames:
                self.app._projector_white_nir_accept_count += 1

    def on_nir_mask_ready(self, vein_mask: np.ndarray) -> None:
        """
        Receive processed vein mask and cache the projector-mapped RGB frame.
        """

        if not self.app.projector_overlay_button.isChecked() or self.app._projector_window is None:
            return
        if getattr(self.app, "_projector_startup_banner_active", False):
            return

        proj_rgb = self.app._project_vein_mask_to_projector_rgb(vein_mask)

        if proj_rgb is None:
            return
        # Apply immediately so we do not wait until the next white phase ends (that
        # path also enforced a minimum cycle interval). Defer only if a white
        # capture phase is somehow still active.
        if self.app._projector_white_phase_active:
            self.app._projector_next_rgb = proj_rgb
            return
        self.app._projector_display_rgb = np.ascontiguousarray(proj_rgb)
        self.app._projector_next_rgb = None
        self.app._projector_window.set_image_rgb(self.app._projector_display_rgb)

    def on_nir_pipeline_done(self) -> None:
        """
        Continue cycle scheduling once NIR processing for current cycle has completed.
        """
        if self.app._projector_wait_for_processing and self.app.projector_overlay_button.isChecked():
            self.app._projector_wait_for_processing = False
            self.schedule_next_projector_white_phase()
