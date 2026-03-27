"""Boot-time empty-scene initialization with a projector countdown.

Used by the main camera application to warn the user, show a numeric countdown on
the projector window, then trigger background capture for RGB hand segmentation.
"""

from __future__ import annotations

import logging

from PyQt5 import QtCore

from projector_window import build_countdown_frame

_log = logging.getLogger("vein.init")


class InitializationController:
    """Drive the boot initialization sequence (countdown, then background capture).

    The controller holds a reference to the main camera GUI (``CameraApp`` in
    ``camera_app``) and calls into its projector window, status label, and
    private background-capture hook.
    """

    def __init__(self, app) -> None:
        """
        :param app: Main camera application instance (``CameraApp`` widget).
        """
        self.app = app

    def start_boot_initialization(self) -> None:
        """Begin initialization: set flags, status text, 3-second projector countdown, then capture.

        Schedules :py:func:`run_boot_countdown_step` with ``value=3``. When the
        countdown reaches zero, the app captures the empty-scene background.
        """
        _log.info("start_boot_initialization")
        self.app._initialization_in_progress = True
        self.app._initialization_done = False
        self.app.bg_status_label.setText("Initialisierung: Bereich freihalten")
        self.show_projector_countdown(3)
        self.run_boot_countdown_step(3)

    def run_boot_countdown_step(self, value: int) -> None:
        """Run one countdown tick or finish with background capture.

        If ``value <= 0``, updates the status label and calls
        ``app._capture_background()``. Otherwise, shows the projector frame for
        ``value`` and schedules the next tick after one second.

        :param value: Seconds remaining (including the current display).
        :type value: int
        """
        if value <= 0:
            _log.info("run_boot_countdown_step: capture background")
            self.app.bg_status_label.setText("Initialisierung: Hintergrundaufnahme")
            self.app._capture_background()
            return
        _log.info("run_boot_countdown_step: tick value=%s", value)
        self.show_projector_countdown(value)
        QtCore.QTimer.singleShot(1000, lambda: self.run_boot_countdown_step(value - 1))

    def show_projector_countdown(self, value: int) -> None:
        """
        If the projector overlay is enabled, show a full-window countdown image.

        No-op when the projector overlay toggle is off or the projector window
        is missing. Uses :py:func:`projector_window.build_countdown_frame`.

        :param value: Integer second to display (e.g. ``3``, ``2``, ``1``).
        :type value: int
        """
        if not self.app.projector_overlay_button.isChecked() or self.app._projector_window is None:
            _log.warning(
                "show_projector_countdown: skipped (checked=%s win=%s) value=%s",
                self.app.projector_overlay_button.isChecked(),
                self.app._projector_window is not None,
                value,
            )
            return
        _log.info(
            "show_projector_countdown: value=%s size=%sx%s",
            value,
            self.app._projector_window.width(),
            self.app._projector_window.height(),
        )
        rgb = build_countdown_frame(
            self.app._projector_window.width(),
            self.app._projector_window.height(),
            value,
            "Bereich freihalten, siehe Anwendung",
        )
        self.app._projector_window.set_image_rgb(rgb)
