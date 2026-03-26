from PyQt5 import QtCore

from projector_window import build_countdown_frame


class InitializationController:
    """Boot-time initialization flow before detection starts."""

    def __init__(self, app):
        self.app = app

    def boot_startup_sequence(self):
        self.app.start_stream()
        if not self.app.projector_overlay_button.isChecked():
            self.app.projector_overlay_button.setChecked(True)
        QtCore.QTimer.singleShot(500, self.start_boot_initialization)

    def start_boot_initialization(self):
        self.app._initialization_in_progress = True
        self.app._initialization_done = False
        self.app.bg_status_label.setText("Initialisierung: Bereich freihalten")
        self.show_projector_countdown(3)
        self.run_boot_countdown_step(3)

    def run_boot_countdown_step(self, value: int):
        if value <= 0:
            self.app.bg_status_label.setText("Initialisierung: Hintergrundaufnahme")
            self.app._capture_background()
            return
        self.show_projector_countdown(value)
        QtCore.QTimer.singleShot(1000, lambda: self.run_boot_countdown_step(value - 1))

    def show_projector_countdown(self, value: int):
        if (
            not self.app.projector_overlay_button.isChecked()
            or self.app._projector_window is None
        ):
            return
        rgb = build_countdown_frame(
            self.app._projector_window.width(),
            self.app._projector_window.height(),
            value,
            "WARNING: Keep area clear",
        )
        self.app._projector_window.set_image_rgb(rgb)
