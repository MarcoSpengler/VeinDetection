"""
Settings dialog assembling existing camera-app control widgets into groups.
"""

from __future__ import annotations

from PyQt5 import QtWidgets


class CameraSettingsDialog(QtWidgets.QDialog):
    """
    Settings window for camera app controls and tunables.
    """

    def __init__(
        self,
        *,
        parent,
        record_format_combo: QtWidgets.QComboBox,
        hand_overlay_check: QtWidgets.QCheckBox,
        bg_layout: QtWidgets.QLayout,
        projector_align_layout: QtWidgets.QLayout,
        nir_pre_layout: QtWidgets.QLayout,
        crop_container: QtWidgets.QWidget,
        save_settings_button: QtWidgets.QPushButton,
    ) -> None:
        """
        Build the grouped settings dialog.

        :param parent: Parent widget (camera app).
        :type parent: QtWidgets.QWidget
        :param record_format_combo: Existing combo box for record format selection.
        :type record_format_combo: QtWidgets.QComboBox
        :param hand_overlay_check: Existing checkbox for hand overlay toggle.
        :type hand_overlay_check: QtWidgets.QCheckBox
        :param bg_layout: Layout with initialization/background controls.
        :type bg_layout: QtWidgets.QLayout
        :param projector_align_layout: Layout with projector/registration controls.
        :type projector_align_layout: QtWidgets.QLayout
        :param nir_pre_layout: Layout with NIR preprocessing controls.
        :type nir_pre_layout: QtWidgets.QLayout
        :param crop_container: Widget containing crop controls.
        :type crop_container: QtWidgets.QWidget
        :param save_settings_button: Existing save button reused in dialog footer.
        :type save_settings_button: QtWidgets.QPushButton
        """
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(980, 780)

        outer = QtWidgets.QVBoxLayout(self)

        group_general = QtWidgets.QGroupBox("Allgemein")
        general_layout = QtWidgets.QHBoxLayout(group_general)
        general_layout.addWidget(QtWidgets.QLabel("Aufnahme-Format:"))
        general_layout.addWidget(record_format_combo)
        general_layout.addWidget(hand_overlay_check)
        general_layout.addStretch(1)
        outer.addWidget(group_general)

        group_init = QtWidgets.QGroupBox("Initialisierung / Hintergrund")
        group_init_layout = QtWidgets.QVBoxLayout(group_init)
        group_init_layout.addLayout(bg_layout)
        outer.addWidget(group_init)

        group_projector = QtWidgets.QGroupBox("Projektor / Registrierung")
        group_projector_layout = QtWidgets.QVBoxLayout(group_projector)
        group_projector_layout.addLayout(projector_align_layout)
        outer.addWidget(group_projector)

        group_nir = QtWidgets.QGroupBox("NIR Verarbeitung")
        group_nir_layout = QtWidgets.QVBoxLayout(group_nir)
        group_nir_layout.addLayout(nir_pre_layout)
        outer.addWidget(group_nir)

        group_crop = QtWidgets.QGroupBox("Kamera-Crop")
        group_crop_layout = QtWidgets.QVBoxLayout(group_crop)
        crop_container.setVisible(True)
        group_crop_layout.addWidget(crop_container)
        outer.addWidget(group_crop)

        footer = QtWidgets.QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(save_settings_button)
        outer.addLayout(footer)

    def open_dialog(self) -> None:
        """
        Show and focus the dialog window.
        """
        self.show()
        self.raise_()
        self.activateWindow()
