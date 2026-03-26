import copy
import os
import time
import numpy as np
import cv2 as cv

# PyQt modules for GUI, images and Qt core functionality
from PyQt5 import QtWidgets, QtGui, QtCore

# Custom camera worker handling acquisition in a separate thread
from camera_calibration import CropRect, apply_crop
from camera_worker import CameraWorker
from projector_overlap_calibration import (
    compute_overlap_calibration,
    homography_to_list,
    build_charuco_board_image,
    build_projector_corner_map,
)
from gui_persistent_config import config_file_path, load_gui_config, save_gui_config
from hand_segmentation import blend_overlay_rgb, segment_hand_from_background
from processing_pipeline import process_images
from segmentation_worker import HandSegmentationWorker


def _numpy_to_qimage(frame: np.ndarray) -> QtGui.QImage:
    """QImage wants bytes + bytes-per-line; numpy only gives a memoryview on some builds."""
    a = np.ascontiguousarray(frame)
    h, w = a.shape[:2]
    bpl = w if a.ndim == 2 else w * a.shape[2]
    fmt = QtGui.QImage.Format_Grayscale8 if a.ndim == 2 else QtGui.QImage.Format_RGB888
    # Avoid creating an extra Python bytes object for each frame.
    return QtGui.QImage(a.data, w, h, bpl, fmt).copy()


def _nir_preview_with_mask_overlay(nir_gray: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    """RGB uint8 preview for QLabel (runs in pipeline thread or GUI)."""
    g = np.ascontiguousarray(nir_gray, dtype=np.uint8)
    if g.ndim == 3:
        g = np.ascontiguousarray(g[:, :, 0])
    m_u8 = (np.clip(mask01.astype(np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([g, g, g], axis=-1)
    return blend_overlay_rgb(rgb, m_u8, color_rgb=(0, 255, 100), alpha=0.35)


class NirPipelineWorker(QtCore.QObject):
    """Runs ``process_images`` off the GUI thread (Frangi / filters can take seconds)."""

    preview_ready = QtCore.pyqtSignal(np.ndarray)
    vein_mask_ready = QtCore.pyqtSignal(np.ndarray)
    error_occurred = QtCore.pyqtSignal(str)

    @QtCore.pyqtSlot(np.ndarray, np.ndarray, object)
    def run(self, nir_u8: np.ndarray, mask: np.ndarray, kwargs: dict):
        try:
            vein_mask = process_images(nir_u8, mask, **kwargs)
            vis = _nir_preview_with_mask_overlay(nir_u8, vein_mask)
            self.preview_ready.emit(np.ascontiguousarray(vis))
            self.vein_mask_ready.emit(np.ascontiguousarray(vein_mask.astype(np.float32)))
        except Exception as e:
            self.error_occurred.emit(str(e))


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
        self._charuco_active = False
        self._layout = QtWidgets.QVBoxLayout()
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.addWidget(self._label)
        self.setLayout(self._layout)
        self.resize(1280, 720)

    def set_left_margin_px(self, px: int):
        """Legacy API; geometric projector mapping no longer uses a manual margin."""
        _ = px
        self._layout.setContentsMargins(0, 0, 0, 0)

    def set_image_rgb(self, rgb: np.ndarray):
        if rgb.size == 0:
            return
        if self._charuco_active:
            return
        self._label.setPixmap(QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb)))

    def enter_charuco_mode(self, rgb: np.ndarray):
        """Show full-screen ChArUco (RGB uint8). Suppresses live mask updates until cleared."""
        if rgb.size == 0:
            return
        self._charuco_active = True
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._label.setScaledContents(True)
        self._label.setPixmap(QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb)))

    def leave_charuco_mode(self, left_margin_px: int):
        self._charuco_active = False
        self._label.clear()
        self.set_left_margin_px(left_margin_px)

    def closeEvent(self, event):
        owner = self._owner
        self._owner = None
        if owner is not None:
            owner._on_projector_window_closed()
        event.accept()


class CameraApp(QtWidgets.QWidget):
    """
    Main GUI for controlling and displaying two cameras.

    Heavy NIR vein processing runs in :class:`NirPipelineWorker` so the GUI thread stays responsive.

    Responsibilities:
    - Construct the graphical user interface
    - Start/stop live camera streaming
    - Start/stop recording
    - Display incoming frames
    - Handle camera errors
    - Cleanly shut down camera workers and the camera manager
    """

    _request_nir_pipeline = QtCore.pyqtSignal(np.ndarray, np.ndarray, object)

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

        self._gui_cfg = load_gui_config()
        self._projector_screen_index = int(self._gui_cfg["projector_screen_index"])
        self._cam_worker_config1 = copy.deepcopy(self._gui_cfg["cam1"])
        self._cam_worker_config2 = copy.deepcopy(self._gui_cfg["cam2"])

        # Window configuration
        self.setWindowTitle("Kamera GUI")
        self.setStyleSheet("background-color: #A7C7E7;")
        wg = self._gui_cfg.get("window_geometry")
        if isinstance(wg, (list, tuple)) and len(wg) == 4:
            x, y, w, h = (int(wg[i]) for i in range(4))
            if w >= 200 and h >= 200:
                self.setGeometry(x, y, w, h)
            else:
                self.resize(1960, 780)
        else:
            self.resize(1960, 780)

        # ------------------------------------------------------------------
        # Image display: RGB | NIR raw (SDK) | NIR processed (CLAHE, etc.)
        # ------------------------------------------------------------------
        preview_w, preview_h = 620, 720
        self.label_rgb = QtWidgets.QLabel("Kein Bild")
        self.label_rgb.setFixedSize(preview_w, preview_h)
        self.label_rgb.setStyleSheet("border: 2px white")
        self.label_rgb.setToolTip("RGB (Cam 1)")

        self.label_nir_raw = QtWidgets.QLabel("Kein Bild")
        self.label_nir_raw.setFixedSize(preview_w, preview_h)
        self.label_nir_raw.setStyleSheet("border: 2px white")
        self.label_nir_raw.setToolTip("NIR unverarbeitet (Cam 2)")

        self.label_nir_proc = QtWidgets.QLabel("Kein Bild")
        self.label_nir_proc.setFixedSize(preview_w, preview_h)
        self.label_nir_proc.setStyleSheet("border: 2px white")
        self.label_nir_proc.setToolTip(
            "Ergebnis nach „NIR einfrieren & verarbeiten“ (kein Live-Processing)."
        )

        # ------------------------------------------------------------------
        # Crop/offset (pixels from each side) for alignment with projector.
        # Order: left, right, top, bottom — matches the on-screen image (same as sliders).
        # ------------------------------------------------------------------
        self._crop_max = 1000
        self._crop1 = {k: int(v) for k, v in self._gui_cfg["crop1"].items()}
        self._crop2 = {k: int(v) for k, v in self._gui_cfg["crop2"].items()}
        self._overlap_homographies = copy.deepcopy(self._gui_cfg.get("overlap_homographies"))
        self._projector_window = None
        self._charuco_restore_projector_checked = False
        self._charuco_proj_wh = (0, 0)

        # Last frames (for background capture) and reference backgrounds
        self._last_frame_rgb = None
        self._last_frame_nir = None
        self._bg_rgb = None
        self._bg_nir = None
        # Einzelbild-Test: eingefrorene Vollbilder (Pipeline läuft nicht live)
        self._test_nir_full = None
        self._test_rgb_full = None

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
        _fmt = self._gui_cfg["record_format"]
        _fi = self.record_format_combo.findText(_fmt)
        if _fi >= 0:
            self.record_format_combo.setCurrentIndex(_fi)
        format_label = QtWidgets.QLabel("Aufnahme-Format:")

        self.hand_overlay_check = QtWidgets.QCheckBox("Hand-Overlay")
        self.hand_overlay_check.setChecked(bool(self._gui_cfg["hand_overlay"]))
        self.hand_overlay_check.setToolTip(
            "Hand-Maske auf der RGB-Vorschau. Differenz zum gespeicherten Leerbild."
        )

        self.bg_capture_button = QtWidgets.QPushButton("Hintergrund aufnehmen")
        self.bg_capture_button.setToolTip(
            "Szene ohne Hand/Gegenstand aufnehmen. Statisches Licht (z. B. Kegel) wird dann ignoriert."
        )
        self.bg_clear_button = QtWidgets.QPushButton("Hintergrund löschen")
        self.bg_clear_button.setToolTip(
            "Referenzbilder entfernen. RGB-Maske braucht danach wieder einen Leerbild-Hintergrund."
        )

        self.bg_diff_spin = QtWidgets.QSpinBox()
        self.bg_diff_spin.setRange(5, 120)
        self.bg_diff_spin.setValue(int(self._gui_cfg["bg_diff_threshold"]))
        self.bg_diff_spin.setPrefix("Δ ")
        self.bg_diff_spin.setToolTip(
            "Schwellwert für die RGB-Leerbild-Differenz (höher = weniger empfindlich). "
            "NIR-Maske nutzt diesen Wert nicht."
        )

        self.bg_status_label = QtWidgets.QLabel("Hintergrund: —")
        self.bg_status_label.setMinimumWidth(180)

        self.projector_overlay_button = QtWidgets.QPushButton("Projektor-Fenster")
        self.projector_overlay_button.setCheckable(True)
        self.projector_overlay_button.setToolTip(
            "Zweites Fenster mit ChArUco-gemappter NIR-Venenmaske "
            "(für den Projektor)."
        )

        self.charuco_overlap_button = QtWidgets.QPushButton("Bildregistrierung")
        self.charuco_overlap_button.setToolTip(
            "Projiziert ein ChArUco-Muster, schätzt Homographien Beamer→Kameras "
            "und setzt gemeinsame Crops (gleiches Seitenverhältnis) auf den sichtbaren Überlapp."
        )
        self.precision_lock_button = QtWidgets.QPushButton("Präzision sperren")
        self.precision_lock_button.setCheckable(True)
        self.precision_lock_button.setToolTip(
            "Sperrt eine lokale Arm-Ausrichtung für präzisere Projektion. "
            "Bei starker Bewegung wird automatisch entsperrt."
        )

        # NIR preprocessing + vein pipeline (all parameters → process_images / preprocess_nir)
        g = self._gui_cfg
        self.nir_clip_spin = QtWidgets.QSpinBox()
        self.nir_clip_spin.setRange(1, 100)
        self.nir_clip_spin.setValue(int(g["nir_clip_limit"]))
        self.nir_clip_spin.setToolTip("CLAHE Clip-Limit (Kontrastbegrenzung).")
        self.nir_grid_spin = QtWidgets.QSpinBox()
        self.nir_grid_spin.setRange(2, 64)
        self.nir_grid_spin.setValue(int(g["nir_grid"]))
        self.nir_grid_spin.setToolTip("CLAHE Kachel-Raster (Breite/Höhe in Zellen).")
        self.nir_gauss_spin = QtWidgets.QSpinBox()
        self.nir_gauss_spin.setRange(1, 31)
        self.nir_gauss_spin.setSingleStep(2)
        self.nir_gauss_spin.setValue(int(g["nir_gauss"]))
        self.nir_gauss_spin.setToolTip(
            "GaussianBlur-Kernel (ungerade Kantenlänge)."
        )
        self.nir_gauss_std_spin = QtWidgets.QDoubleSpinBox()
        self.nir_gauss_std_spin.setRange(0.1, 50.0)
        self.nir_gauss_std_spin.setDecimals(2)
        self.nir_gauss_std_spin.setSingleStep(0.5)
        self.nir_gauss_std_spin.setValue(float(g.get("nir_gauss_std", 1.0)))
        self.nir_second_gauss_spin = QtWidgets.QSpinBox()
        self.nir_second_gauss_spin.setRange(1, 31)
        self.nir_second_gauss_spin.setSingleStep(2)
        self.nir_second_gauss_spin.setValue(int(g.get("nir_second_gauss", 5)))
        self.nir_second_gauss_spin.setToolTip(
            "Zweiter GaussianBlur-Kernel nach CLAHE (ungerade Kantenlaenge)."
        )
        self.nir_second_gauss_std_spin = QtWidgets.QDoubleSpinBox()
        self.nir_second_gauss_std_spin.setRange(0.1, 50.0)
        self.nir_second_gauss_std_spin.setDecimals(2)
        self.nir_second_gauss_std_spin.setSingleStep(0.5)
        self.nir_second_gauss_std_spin.setValue(float(g.get("nir_second_gauss_std", 5.0)))
        self.nir_morph_close_spin = QtWidgets.QSpinBox()
        self.nir_morph_close_spin.setRange(1, 31)
        self.nir_morph_close_spin.setSingleStep(2)
        self.nir_morph_close_spin.setValue(int(g["nir_morph_close"]))
        self.nir_morph_close_spin.setToolTip("Morphologisches Closing (Kernel-Kante, ungerade).")

        self.nir_frangi_sigma_min_spin = QtWidgets.QSpinBox()
        self.nir_frangi_sigma_min_spin.setRange(1, 20)
        self.nir_frangi_sigma_min_spin.setValue(
            int(g.get("nir_frangi_sigma_min", g.get("nir_frangi_sigma", 3)))
        )
        self.nir_frangi_sigma_max_spin = QtWidgets.QSpinBox()
        self.nir_frangi_sigma_max_spin.setRange(1, 20)
        self.nir_frangi_sigma_max_spin.setValue(
            int(g.get("nir_frangi_sigma_max", g.get("nir_frangi_sigma", 3)))
        )

        self.nir_filter_alpha_spin = QtWidgets.QDoubleSpinBox()
        self.nir_filter_alpha_spin.setRange(0.01, 10.0)
        self.nir_filter_alpha_spin.setDecimals(3)
        self.nir_filter_alpha_spin.setValue(float(g["nir_filter_alpha"]))
        self.nir_filter_beta_spin = QtWidgets.QDoubleSpinBox()
        self.nir_filter_beta_spin.setRange(0.01, 10.0)
        self.nir_filter_beta_spin.setDecimals(3)
        self.nir_filter_beta_spin.setValue(float(g["nir_filter_beta"]))
        self.nir_filter_gamma_spin = QtWidgets.QDoubleSpinBox()
        self.nir_filter_gamma_spin.setRange(0.01, 10.0)
        self.nir_filter_gamma_spin.setDecimals(3)
        self.nir_filter_gamma_spin.setValue(float(g["nir_filter_gamma"]))
        self.nir_vein_threshold_spin = QtWidgets.QDoubleSpinBox()
        self.nir_vein_threshold_spin.setRange(0.001, 0.999)
        self.nir_vein_threshold_spin.setDecimals(4)
        self.nir_vein_threshold_spin.setSingleStep(0.01)
        self.nir_vein_threshold_spin.setValue(float(g["nir_vein_threshold"]))
        self.nir_hair_threshold_spin = QtWidgets.QDoubleSpinBox()
        self.nir_hair_threshold_spin.setRange(0.001, 0.999)
        self.nir_hair_threshold_spin.setDecimals(4)
        self.nir_hair_threshold_spin.setSingleStep(0.01)
        self.nir_hair_threshold_spin.setValue(float(g.get("nir_hair_threshold", 0.2)))
        self.nir_hair_threshold_spin.setToolTip(
            "Meijering auf dem Roh-NIR: Haare als dünne Strukturen; "
            "Schwelle für die Abzugs-Maske (vor leichter Dilatation)."
        )
        self.nir_vein_bin_close_spin = QtWidgets.QSpinBox()
        self.nir_vein_bin_close_spin.setRange(0, 31)
        self.nir_vein_bin_close_spin.setValue(int(g.get("nir_vein_bin_close", 0)))
        self.nir_vein_bin_close_spin.setToolTip(
            "Nach Frangi-Schwelle: morphologisches Closing auf der Venen-Maske (Ellipse k×k). "
            "0 = aus, ≥3 verbindet kurze Lücken. Ungerade Kante wird erzwungen."
        )
        self.nir_vein_min_area_spin = QtWidgets.QSpinBox()
        self.nir_vein_min_area_spin.setRange(0, 5000)
        self.nir_vein_min_area_spin.setSingleStep(10)
        self.nir_vein_min_area_spin.setValue(int(g.get("nir_vein_min_area", 0)))
        self.nir_vein_min_area_spin.setToolTip(
            "Nach Closing: zusammenhängende Bereiche unter dieser Pixelzahl entfernen "
            "(Haar-/Rauschflecken). 0 = aus."
        )

        self._nir_pipeline_refresh_widgets = [
            self.nir_clip_spin,
            self.nir_grid_spin,
            self.nir_gauss_spin,
            self.nir_gauss_std_spin,
            self.nir_second_gauss_spin,
            self.nir_second_gauss_std_spin,
            self.nir_morph_close_spin,
            self.nir_frangi_sigma_min_spin,
            self.nir_frangi_sigma_max_spin,
            self.nir_filter_alpha_spin,
            self.nir_filter_beta_spin,
            self.nir_filter_gamma_spin,
            self.nir_vein_threshold_spin,
            self.nir_hair_threshold_spin,
            self.nir_vein_bin_close_spin,
            self.nir_vein_min_area_spin,
        ]
        _nir_compact_max = 76
        _nir_compact_max_d = 88
        for w in self._nir_pipeline_refresh_widgets:
            w.setMaximumWidth(
                _nir_compact_max_d
                if isinstance(w, QtWidgets.QDoubleSpinBox)
                else _nir_compact_max
            )
            w.valueChanged.connect(self._refresh_nir_preview)

        self.toggle_crop_button = QtWidgets.QPushButton("Cam-Crop anzeigen")
        self.toggle_crop_button.setCheckable(True)
        self.toggle_crop_button.setChecked(bool(self._gui_cfg["show_crop_panel"]))
        self.toggle_crop_button.setToolTip(
            "Crop-Slider ein-/ausblenden."
        )

        self.save_settings_button = QtWidgets.QPushButton("Einstellungen speichern")
        self.save_settings_button.setToolTip(
            "Crops, NIR-Parameter, Fenstergröße u. a. als Standard speichern "
            f"({config_file_path()})."
        )

        self.nir_test_capture_button = QtWidgets.QPushButton("NIR einfrieren & verarbeiten")
        self.nir_test_capture_button.setToolTip(
            "Aktuelle Live-Frames (NIR, optional RGB für Hand-Maske) einmal speichern "
            "und die Pipeline ausführen. Kein kontinuierliches Live-Processing."
        )
        self.nir_test_clear_button = QtWidgets.QPushButton("Test zurücksetzen")
        self.nir_test_clear_button.setToolTip(
            "Eingefrorenes Einzelbild verwerfen; NIR-Maske-Vorschau leeren."
        )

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
            self.charuco_overlap_button,
            self.precision_lock_button,
            self.toggle_crop_button,
            self.save_settings_button,
            self.nir_test_capture_button,
            self.nir_test_clear_button,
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
        self.charuco_overlap_button.clicked.connect(self._on_charuco_overlap_clicked)
        self.precision_lock_button.toggled.connect(self._on_precision_lock_toggled)
        self.toggle_crop_button.toggled.connect(self._on_toggle_crop_sliders)
        self.bg_capture_button.clicked.connect(self._capture_background)
        self.bg_clear_button.clicked.connect(self._clear_background)
        self.save_settings_button.clicked.connect(self._on_save_settings_clicked)
        self.nir_test_capture_button.clicked.connect(self._on_nir_test_capture)
        self.nir_test_clear_button.clicked.connect(self._on_nir_test_clear)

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
        button_layout.addWidget(self.toggle_crop_button)
        button_layout.addWidget(self.save_settings_button)
        self.record_format_combo.currentTextChanged.connect(self._on_record_format_changed)

        bg_layout = QtWidgets.QHBoxLayout()
        bg_layout.addWidget(self.bg_capture_button)
        bg_layout.addWidget(self.bg_clear_button)
        bg_layout.addWidget(QtWidgets.QLabel("Schwellwert:"))
        bg_layout.addWidget(self.bg_diff_spin)
        bg_layout.addWidget(self.bg_status_label)
        bg_layout.addStretch(1)

        projector_align_layout = QtWidgets.QHBoxLayout()
        projector_align_layout.addWidget(QtWidgets.QLabel("Projektor:"))
        projector_align_layout.addWidget(self.projector_overlay_button)
        projector_align_layout.addWidget(self.charuco_overlap_button)
        projector_align_layout.addWidget(self.precision_lock_button)
        projector_align_layout.addStretch(1)

        nir_mask_row = QtWidgets.QHBoxLayout()
        nir_mask_row.addWidget(QtWidgets.QLabel("NIR-Vorschau: Maske"))
        nir_mask_row.addWidget(self.nir_test_capture_button)
        nir_mask_row.addWidget(self.nir_test_clear_button)
        nir_mask_row.addStretch(1)

        nir_pre_inner = QtWidgets.QWidget()
        nir_pre_grid = QtWidgets.QGridLayout(nir_pre_inner)
        nir_pre_grid.setHorizontalSpacing(10)
        nir_pre_grid.setColumnStretch(5, 1)
        _nir_row = 0
        _nir_col = 0

        def _nir_pair(*widgets):
            box = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(box)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(4)
            for ww in widgets:
                h.addWidget(ww)
            return box

        def _nir_add(lab: str, w: QtWidgets.QWidget):
            nonlocal _nir_row, _nir_col
            nir_pre_grid.addWidget(QtWidgets.QLabel(lab), _nir_row, _nir_col)
            nir_pre_grid.addWidget(w, _nir_row, _nir_col + 1)
            _nir_col += 2
            if _nir_col >= 6:
                _nir_col = 0
                _nir_row += 1

        _nir_add("CLAHE Clip", self.nir_clip_spin)
        _nir_add("CLAHE Raster", self.nir_grid_spin)
        _nir_add("Gauss 1 Kernel", self.nir_gauss_spin)
        _nir_add("Gauss 1 σ", self.nir_gauss_std_spin)
        _nir_add("Gauss 2 Kernel", self.nir_second_gauss_spin)
        _nir_add("Gauss 2 σ", self.nir_second_gauss_std_spin)
        _nir_add("Morph Close k", self.nir_morph_close_spin)
        _nir_add("Frangi σ min/max", _nir_pair(self.nir_frangi_sigma_min_spin, self.nir_frangi_sigma_max_spin))
        _nir_add("Frangi α / β", _nir_pair(self.nir_filter_alpha_spin, self.nir_filter_beta_spin))
        _nir_add("Frangi γ", self.nir_filter_gamma_spin)
        _nir_add("Venen-Schl.", self.nir_vein_threshold_spin)
        _nir_add("Haar-Schl.", self.nir_hair_threshold_spin)
        _nir_add("Venen-Close k", self.nir_vein_bin_close_spin)
        _nir_add("Venen min. px", self.nir_vein_min_area_spin)

        nir_pre_scroll = QtWidgets.QScrollArea()
        nir_pre_scroll.setWidgetResizable(True)
        nir_pre_scroll.setWidget(nir_pre_inner)
        nir_pre_scroll.setMinimumHeight(120)
        nir_pre_scroll.setMaximumHeight(220)

        nir_pre_layout = QtWidgets.QVBoxLayout()
        nir_pre_layout.addLayout(nir_mask_row)
        nir_pre_layout.addWidget(nir_pre_scroll)

        # Horizontal layout for image displays
        image_layout = QtWidgets.QHBoxLayout()
        image_layout.addWidget(self.label_rgb)
        image_layout.addWidget(self.label_nir_raw)
        image_layout.addWidget(self.label_nir_proc)

        # ------------------------------------------------------------------
        # Crop sliders: 4 per camera (left, right, top, bottom), value in px
        # ------------------------------------------------------------------
        self._crop_sliders_1, self._crop_controls_1 = self._make_crop_panel("Cam1 (RGB)", self._crop1)
        self._crop_sliders_2, self._crop_controls_2 = self._make_crop_panel("Cam2 (NIR)", self._crop2)

        crop_row = QtWidgets.QHBoxLayout()
        crop_row.addLayout(self._crop_sliders_1)
        crop_row.addLayout(self._crop_sliders_2)

        self.crop_container = QtWidgets.QWidget()
        self.crop_container.setLayout(crop_row)
        self.crop_container.setVisible(self.toggle_crop_button.isChecked())
        if self.toggle_crop_button.isChecked():
            self.toggle_crop_button.setText("Cam-Crop ausblenden")

        # Main layout: buttons, images, crop (frames are already 180°-corrected in worker)
        main_layout = QtWidgets.QVBoxLayout()
        main_layout.addLayout(button_layout)
        main_layout.addLayout(bg_layout)
        main_layout.addLayout(projector_align_layout)
        main_layout.addLayout(nir_pre_layout)
        main_layout.addLayout(image_layout)
        main_layout.addWidget(self.crop_container)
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
            config=self._cam_worker_config1,
        )

        self.cam_thread2 = CameraWorker(
            cam=self.cam2,
            cam_id=self.cam_id2,
            parent=None,
            dir=path2,
            config=self._cam_worker_config2,
        )
        self.cam_thread1.set_record_crop(self._crop1)
        self.cam_thread2.set_record_crop(self._crop2)

        # ------------------------------------------------------------------
        # Hand segmentation + preview blending (image processing pipeline thread)
        # ------------------------------------------------------------------
        self._seg_thread = QtCore.QThread()
        self._seg_worker = HandSegmentationWorker()
        self._seg_worker.moveToThread(self._seg_thread)
        self._seg_thread.started.connect(self._seg_worker.start)
        self._seg_worker.rgb_preview_ready.connect(
            self._apply_rgb_preview, QtCore.Qt.QueuedConnection
        )
        self._seg_worker.projector_preview_ready.connect(
            self._apply_projector_preview, QtCore.Qt.QueuedConnection
        )
        self._seg_worker.error_occurred.connect(
            self._on_seg_error, QtCore.Qt.QueuedConnection
        )
        self._seg_thread.start()

        # NIR vein pipeline (Frangi, etc.) off the GUI thread — avoids freezes / crashes from blocking the event loop
        self._nir_pipeline_busy = False
        self._nir_rerun_pending = False
        self._suppress_projector_until_foreground = False
        self._latest_nir_hand_mask_cropped = None
        self._projector_cycle_white_ms = 300
        self._projector_cycle_white_max_ms = 800
        self._projector_cycle_interval_ms = 2000
        self._projector_display_rgb = None
        self._projector_next_rgb = None
        self._projector_cycle_anchor_t = 0.0
        self._projector_wait_for_processing = False
        self._projector_white_phase_active = False
        self._projector_white_phase_started_at = 0.0
        self._projector_white_rgb_frame = None
        self._projector_white_nir_frame = None
        self._projector_white_rgb_count = 0
        self._projector_white_nir_count = 0
        self._projector_white_rgb_accept_count = 0
        self._projector_white_nir_accept_count = 0
        self._projector_white_skip_initial_frames = 1
        self._projector_white_required_frames = 1
        self._projector_white_extend_ms = 80
        self._debug_cycle_dump_enabled = True
        self._debug_cycle_dump_dir = os.path.join(self.output_dir, "debug_cycle")
        self._debug_cycle_idx = 0
        self._debug_active_idx = None
        self._latest_vein_mask_cropped = None
        self._precision_lock_ref_hand_mask = None
        self._precision_lock_ref_vein_mask = None
        self._precision_lock_affine_inv = None
        self._precision_refine_active = False
        self._precision_refine_nir_frames = []
        self._precision_refine_target_frames = 8
        self._precision_refine_timeout_ms = 1400
        self._precision_refine_deadline_t = 0.0
        self._precision_lock_max_shift_px = 55.0
        self._precision_lock_max_angle_deg = 18.0
        self._precision_lock_min_scale = 0.85
        self._precision_lock_max_scale = 1.20
        self._precision_lock_min_iou = 0.55
        os.makedirs(self._debug_cycle_dump_dir, exist_ok=True)
        self._projector_cycle_timer = QtCore.QTimer(self)
        self._projector_cycle_timer.setSingleShot(True)
        self._projector_cycle_timer.timeout.connect(self._start_projector_white_phase)
        self._bg_capture_pending = False
        self._bg_capture_frames_target = 4
        self._bg_capture_rgb_frames = []
        self._bg_capture_nir_frames = []
        self._bg_capture_delay_ms = 700
        self._nir_preview_timer = QtCore.QTimer(self)
        self._nir_preview_timer.setSingleShot(True)
        self._nir_preview_timer.setInterval(220)
        self._nir_preview_timer.timeout.connect(self._emit_nir_pipeline_job)

        self._nir_pipeline_thread = QtCore.QThread(self)
        self._nir_pipeline_worker = NirPipelineWorker()
        self._nir_pipeline_worker.moveToThread(self._nir_pipeline_thread)
        self._nir_pipeline_worker.preview_ready.connect(
            self._on_nir_preview_ready, QtCore.Qt.QueuedConnection
        )
        self._nir_pipeline_worker.vein_mask_ready.connect(
            self._on_nir_vein_mask_ready, QtCore.Qt.QueuedConnection
        )
        self._nir_pipeline_worker.error_occurred.connect(
            self._on_nir_preview_error, QtCore.Qt.QueuedConnection
        )
        self._request_nir_pipeline.connect(
            self._nir_pipeline_worker.run, QtCore.Qt.QueuedConnection
        )
        self._nir_pipeline_thread.start()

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

        self.bg_diff_spin.valueChanged.connect(self._on_seg_params_changed)
        self.hand_overlay_check.stateChanged.connect(self._on_seg_params_changed)
        self.projector_overlay_button.toggled.connect(self._on_seg_params_changed)

    def _on_save_settings_clicked(self):
        ok, err = self._persist_gui_settings()
        if ok:
            QtWidgets.QMessageBox.information(
                self,
                "Einstellungen",
                f"Gespeichert unter:\n{config_file_path()}",
            )
        else:
            QtWidgets.QMessageBox.critical(
                self,
                "Einstellungen",
                f"Speichern fehlgeschlagen:\n{err}",
            )

    def _persist_gui_settings(self):
        """
        Write current GUI state to disk.

        Returns
        -------
        (ok, err_msg) : (bool, str)
            err_msg is empty on success.
        """
        try:
            data = self._gui_config_dict()
        except Exception as e:
            msg = str(e)
            print(f"[GUI config] build dict failed: {msg}")
            return False, msg
        if save_gui_config(data):
            return True, ""
        return False, f"Konnte Datei nicht schreiben (siehe Konsole).\n{config_file_path()}"

    def _gui_config_dict(self) -> dict:
        geo = self.geometry()
        return {
            "crop1": {k: int(v) for k, v in self._crop1.items()},
            "crop2": {k: int(v) for k, v in self._crop2.items()},
            "overlap_homographies": copy.deepcopy(self._overlap_homographies),
            "record_format": self.record_format_combo.currentText().strip(),
            "hand_overlay": self.hand_overlay_check.isChecked(),
            "bg_diff_threshold": int(self.bg_diff_spin.value()),
            "projector_left_margin_px": 0,
            "projector_screen_index": int(self._projector_screen_index),
            "nir_clip_limit": int(self.nir_clip_spin.value()),
            "nir_grid": int(self.nir_grid_spin.value()),
            "nir_gauss": int(self.nir_gauss_spin.value()),
            "nir_second_gauss": int(self.nir_second_gauss_spin.value()),
            "nir_second_gauss_std": float(self.nir_second_gauss_std_spin.value()),
            "nir_frangi_sigma_min": int(self.nir_frangi_sigma_min_spin.value()),
            "nir_frangi_sigma_max": int(self.nir_frangi_sigma_max_spin.value()),
            "nir_filter_alpha": float(self.nir_filter_alpha_spin.value()),
            "nir_filter_beta": float(self.nir_filter_beta_spin.value()),
            "nir_filter_gamma": float(self.nir_filter_gamma_spin.value()),
            "nir_vein_threshold": float(self.nir_vein_threshold_spin.value()),
            "nir_hair_threshold": float(self.nir_hair_threshold_spin.value()),
            "nir_vein_bin_close": int(self.nir_vein_bin_close_spin.value()),
            "nir_vein_min_area": int(self.nir_vein_min_area_spin.value()),
            "nir_gauss_std": float(self.nir_gauss_std_spin.value()),
            "nir_morph_close": int(self.nir_morph_close_spin.value()),
            "show_crop_panel": self.toggle_crop_button.isChecked(),
            "window_geometry": [geo.x(), geo.y(), geo.width(), geo.height()],
            "cam1": copy.deepcopy(self._cam_worker_config1),
            "cam2": copy.deepcopy(self._cam_worker_config2),
        }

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

        Returns
        -------
        layout : QHBoxLayout
        controls : dict
            side -> {"slider": QSlider, "spin": QSpinBox}
        """
        group = QtWidgets.QGroupBox(title)
        group.setStyleSheet("QGroupBox { font-weight: bold; }")
        layout = QtWidgets.QVBoxLayout(group)
        sides = ("left", "right", "top", "bottom")
        controls = {}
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
                self._on_seg_params_changed()

            self._link_slider_spin_int(slider, spin, on_val)
            row.addWidget(name)
            row.addWidget(slider, 1)
            row.addWidget(spin)
            layout.addLayout(row)
            controls[side] = {"slider": slider, "spin": spin}
        group.setLayout(layout)
        out = QtWidgets.QHBoxLayout()
        out.addWidget(group)
        return out, controls

    def _sync_crop_ui_from_dict(self, crop_dict: dict, controls: dict):
        """Push crop_dict values into slider/spin widgets (GUI thread)."""
        for side, w in controls.items():
            v = int(max(0, crop_dict.get(side, 0)))
            cap = max(self._crop_max, v)
            w["slider"].setMaximum(cap)
            w["spin"].setMaximum(cap)
            crop_dict[side] = v
            w["slider"].blockSignals(True)
            w["spin"].blockSignals(True)
            w["slider"].setValue(v)
            w["spin"].setValue(v)
            w["slider"].blockSignals(False)
            w["spin"].blockSignals(False)

    def _refresh_rgb_preview(self):
        """Re-run display from last RGB frame (e.g. after clearing background) without waiting for Cam1."""
        if self._last_frame_rgb is None:
            return
        self._seg_worker.publish_rgb(
            np.ascontiguousarray(self._last_frame_rgb).copy(),
            self._segmentation_meta_rgb(),
        )

    def _segmentation_meta_rgb(self) -> dict:
        """Small dict only — background lives on HandSegmentationWorker (set_background)."""
        return {
            "crop1": {k: int(v) for k, v in self._crop1.items()},
            "diff_threshold": int(self.bg_diff_spin.value()),
            "overlay": self.hand_overlay_check.isChecked(),
            # Projector output is generated from the NIR vein mask using ChArUco homography.
            "projector": False,
        }

    def _on_seg_params_changed(self, *_args):
        """Re-run RGB segmentation or NIR raw preview when params / crops change."""
        self.cam_thread1.set_record_crop(self._crop1)
        self.cam_thread2.set_record_crop(self._crop2)
        if self._last_frame_rgb is not None:
            self._seg_worker.publish_rgb(
                np.ascontiguousarray(self._last_frame_rgb).copy(),
                self._segmentation_meta_rgb(),
            )
        if self._last_frame_nir is not None:
            self._update_nir_raw_preview()
            self._schedule_processed_nir_preview()

    def _apply_rgb_preview(self, rgb: np.ndarray):
        if rgb.size == 0:
            return
        self._set_label_rgb(self.label_rgb, rgb)

    def _apply_projector_preview(self, rgb: np.ndarray):
        if rgb.size == 0:
            return
        if self.projector_overlay_button.isChecked() and self._projector_window is not None:
            self._projector_window.set_image_rgb(rgb)

    def _on_seg_error(self, msg: str):
        print(f"[SEG] {msg}")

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
        self._last_frame_rgb = np.ascontiguousarray(frame)
        if self._projector_white_phase_active:
            self._projector_white_rgb_frame = self._last_frame_rgb.copy()
            self._projector_white_rgb_count += 1
            if self._projector_white_rgb_count > self._projector_white_skip_initial_frames:
                self._projector_white_rgb_accept_count += 1
        if self._bg_capture_pending:
            self._bg_capture_rgb_frames.append(self._last_frame_rgb.copy())
            self._try_finalize_background_capture()
        self._seg_worker.publish_rgb(frame, self._segmentation_meta_rgb())
        if self._last_frame_nir is not None:
            self._update_nir_label()

    def update_image2(self, frame: np.ndarray):
        """Update GUI image for camera 2 (NIR); raw crop updates live; mask preview is Einzelbild-only."""
        self._last_frame_nir = np.ascontiguousarray(frame)
        if self._precision_refine_active:
            self._precision_refine_nir_frames.append(self._last_frame_nir.copy())
            now_t = time.monotonic()
            if (
                len(self._precision_refine_nir_frames) >= self._precision_refine_target_frames
                or now_t >= self._precision_refine_deadline_t
            ):
                self._finish_precision_refine()
        if self._projector_white_phase_active:
            self._projector_white_nir_frame = self._last_frame_nir.copy()
            self._projector_white_nir_count += 1
            if self._projector_white_nir_count > self._projector_white_skip_initial_frames:
                self._projector_white_nir_accept_count += 1
        if self._bg_capture_pending:
            self._bg_capture_nir_frames.append(self._last_frame_nir.copy())
            self._try_finalize_background_capture()
        self._update_nir_label()

    def _rgb_hand_mask_for_nir_preprocess(
        self,
        nir_hw: tuple,
        rgb_frame=None,
        *,
        freeze_rgb: bool = False,
    ) -> np.ndarray:
        """
        Same hand mask as RGB segmentation (bg diff + Cam1 crop), for NIR preprocess.

        `preprocess_nir` resizes the mask to the NIR frame; when no mask is available,
        use all-foreground so CLAHE/Gauss still run on the full NIR crop.

        If ``freeze_rgb`` is True, only ``rgb_frame`` is used (no fallback to live RGB);
        when it is None, the mask is all-foreground.
        """
        h, w = int(nir_hw[0]), int(nir_hw[1])
        if freeze_rgb:
            rgb_src = rgb_frame
        else:
            rgb_src = rgb_frame if rgb_frame is not None else self._last_frame_rgb
        if (
            rgb_src is None
            or self._bg_rgb is None
            or rgb_src.shape[:2] != self._bg_rgb.shape[:2]
        ):
            return np.full((h, w), 255, dtype=np.uint8)
        seg = segment_hand_from_background(
            np.ascontiguousarray(rgb_src),
            np.ascontiguousarray(self._bg_rgb),
            diff_threshold=int(self.bg_diff_spin.value()),
        )
        crop_rect = CropRect.from_dict(self._crop1)
        rgb_mask_cropped, _ = apply_crop(seg.mask, crop_rect)
        if rgb_mask_cropped is None or rgb_mask_cropped.size == 0:
            return np.full((h, w), 255, dtype=np.uint8)
        return np.ascontiguousarray(rgb_mask_cropped)


    def _nir_pipeline_kwargs(self) -> dict:
        return {
            "min_sigma": int(self.nir_frangi_sigma_min_spin.value()),
            "max_sigma": int(self.nir_frangi_sigma_max_spin.value()),
            "frangi_alpha": float(self.nir_filter_alpha_spin.value()),
            "frangi_beta": float(self.nir_filter_beta_spin.value()),
            "frangi_gamma": float(self.nir_filter_gamma_spin.value()),
            "vein_threshold": float(self.nir_vein_threshold_spin.value()),
            "hair_threshold": float(self.nir_hair_threshold_spin.value()),
            "clahe_clip_limit": int(self.nir_clip_spin.value()),
            "clahe_grid_size": int(self.nir_grid_spin.value()),
            "first_gauss_kernel_size": int(self.nir_gauss_spin.value()),
            "first_gauss_std": float(self.nir_gauss_std_spin.value()),
            "second_gauss_kernel_size": int(self.nir_second_gauss_spin.value()),
            "second_gauss_std": float(self.nir_second_gauss_std_spin.value()),
            "morph_close_kernel_size": int(self.nir_morph_close_spin.value()),
            "vein_bin_close_size": int(self.nir_vein_bin_close_spin.value()),
            "vein_min_component_area": int(self.nir_vein_min_area_spin.value()),
        }

    def _snapshot_nir_pipeline_inputs(
        self,
        *,
        allow_suppressed: bool = False,
        nir_full_frame: np.ndarray = None,
        rgb_full_frame: np.ndarray = None,
    ):
        """Return (nir_u8, hand_mask, kwargs) or None from the latest live frame."""
        nir_src = self._last_frame_nir if nir_full_frame is None else nir_full_frame
        rgb_src = self._last_frame_rgb if rgb_full_frame is None else rgb_full_frame
        if nir_src is None:
            return None
        c = self._crop2
        crop_tuple = (c["left"], c["right"], c["top"], c["bottom"])
        cropped = self._crop_nir_frame(nir_src, crop_tuple)
        if cropped.size == 0:
            return None
        try:
            mask = self._rgb_hand_mask_for_nir_preprocess(
                cropped.shape[:2],
                rgb_frame=rgb_src,
                freeze_rgb=False,
            )
            self._latest_nir_hand_mask_cropped = np.ascontiguousarray(mask).copy()
        except Exception as e:
            print(f"[NIR] hand mask: {e}")
            return None
        if self._suppress_projector_until_foreground and not allow_suppressed:
            self._show_projector_white_roi()
            return None
        nir_u8 = np.ascontiguousarray(cropped)
        if nir_u8.ndim == 3:
            nir_u8 = np.ascontiguousarray(nir_u8[:, :, 0])
        return nir_u8, mask, self._nir_pipeline_kwargs()

    def _emit_nir_pipeline_job(self):
        """Debounced entry point; forwards a snapshot to :class:`NirPipelineWorker`."""
        if self._nir_pipeline_busy:
            self._nir_rerun_pending = True
            return
        snap = self._snapshot_nir_pipeline_inputs()
        if snap is None:
            return
        nir_u8, mask, kwargs = snap
        self._nir_pipeline_busy = True
        self._request_nir_pipeline.emit(
            np.ascontiguousarray(nir_u8),
            np.ascontiguousarray(mask),
            dict(kwargs),
        )

    def _on_nir_preview_ready(self, vis: np.ndarray):
        self._nir_pipeline_busy = False
        self._set_label_nir(self.label_nir_proc, vis)
        if self._projector_wait_for_processing and self.projector_overlay_button.isChecked():
            self._projector_wait_for_processing = False
            self._schedule_next_projector_white_phase()
        if self._nir_rerun_pending:
            self._nir_rerun_pending = False
            self._emit_nir_pipeline_job()

    def _on_nir_preview_error(self, msg: str):
        print(f"[NIR pipeline] {msg}")
        self._nir_pipeline_busy = False
        self._debug_active_idx = None
        if self._projector_wait_for_processing and self.projector_overlay_button.isChecked():
            self._projector_wait_for_processing = False
            self._schedule_next_projector_white_phase()
        if self._nir_rerun_pending:
            self._nir_rerun_pending = False
            self._emit_nir_pipeline_job()

    def _on_nir_vein_mask_ready(self, vein_mask: np.ndarray):
        """Project the NIR crop mask into projector pixel coordinates."""
        self._latest_vein_mask_cropped = np.ascontiguousarray(vein_mask.astype(np.float32))
        self._debug_save_cycle_vein_mask(vein_mask)
        if not self.projector_overlay_button.isChecked() or self._projector_window is None:
            return
        hand_override = None
        mask_for_projection = vein_mask
        if self._precision_lock_affine_inv is not None:
            current_hand = self._latest_nir_hand_mask_cropped
            if not self._precision_lock_is_stable(current_hand):
                self._disable_precision_lock("Armbewegung zu groß")
            else:
                hand_override = current_hand
        elif self._precision_lock_ref_hand_mask is not None and self._precision_lock_ref_vein_mask is not None:
            current_hand = self._latest_nir_hand_mask_cropped
            stabilized = self._stabilize_precision_lock_masks(current_hand)
            if stabilized is None:
                self._disable_precision_lock("Bewegung erkannt")
            else:
                mask_for_projection, hand_override = stabilized
        proj_rgb = self._project_vein_mask_to_projector_rgb(mask_for_projection, hand_mask_override=hand_override)
        if proj_rgb is None:
            return
        self._projector_next_rgb = proj_rgb

    def _debug_save_cycle_inputs(self, idx: int, rgb_full_frame: np.ndarray, nir_u8: np.ndarray):
        if not self._debug_cycle_dump_enabled:
            return
        try:
            if rgb_full_frame is not None and rgb_full_frame.size > 0:
                rgb = np.ascontiguousarray(rgb_full_frame)
                if rgb.ndim == 3 and rgb.shape[2] >= 3:
                    rgb_bgr = cv.cvtColor(rgb[:, :, :3], cv.COLOR_RGB2BGR)
                else:
                    rgb_bgr = rgb
                cv.imwrite(os.path.join(self._debug_cycle_dump_dir, f"rgb_{idx}.png"), rgb_bgr)
            if nir_u8 is not None and nir_u8.size > 0:
                cv.imwrite(
                    os.path.join(self._debug_cycle_dump_dir, f"nir_{idx}.png"),
                    np.ascontiguousarray(nir_u8),
                )
        except Exception as e:
            print(f"[DEBUG cycle save inputs] {e}")

    def _debug_save_cycle_vein_mask(self, vein_mask: np.ndarray):
        if not self._debug_cycle_dump_enabled:
            return
        idx = self._debug_active_idx
        if idx is None:
            return
        try:
            v = np.clip(np.asarray(vein_mask, dtype=np.float32), 0.0, 1.0)
            v = np.ascontiguousarray((v * 255.0).astype(np.uint8))
            cv.imwrite(os.path.join(self._debug_cycle_dump_dir, f"veins_{idx}.png"), v)
        except Exception as e:
            print(f"[DEBUG cycle save veins] {e}")
        finally:
            self._debug_active_idx = None

    def _project_vein_mask_to_projector_rgb(self, vein_mask: np.ndarray, hand_mask_override: np.ndarray = None):
        ov = self._overlap_homographies
        try:
            proj_w = proj_h = 0
            proj_to_nir = None
            if isinstance(ov, dict):
                proj_wh = ov.get("projector_wh")
                if isinstance(proj_wh, (list, tuple)) and len(proj_wh) == 2:
                    proj_w, proj_h = int(proj_wh[0]), int(proj_wh[1])
                p2n = ov.get("proj_to_nir")
                if p2n is not None:
                    proj_to_nir = np.asarray(p2n, dtype=np.float64).reshape(3, 3)
            if (proj_w <= 1 or proj_h <= 1) and self._projector_window is not None:
                proj_w = max(2, int(self._projector_window.width()))
                proj_h = max(2, int(self._projector_window.height()))
            if proj_w <= 1 or proj_h <= 1:
                return None

            src = np.clip(vein_mask.astype(np.float32), 0.0, 1.0)
            hand_src = hand_mask_override if hand_mask_override is not None else self._latest_nir_hand_mask_cropped
            if hand_src is None:
                hand_src = np.full_like(src, 255, dtype=np.uint8)
            hand_src = (np.asarray(hand_src) > 127).astype(np.float32)
            if self._precision_lock_affine_inv is not None:
                h0, w0 = src.shape[:2]
                src = cv.warpAffine(
                    src,
                    self._precision_lock_affine_inv.astype(np.float32),
                    (w0, h0),
                    flags=cv.INTER_LINEAR,
                    borderMode=cv.BORDER_CONSTANT,
                    borderValue=0,
                )
                hand_src = cv.warpAffine(
                    hand_src,
                    self._precision_lock_affine_inv.astype(np.float32),
                    (w0, h0),
                    flags=cv.INTER_LINEAR,
                    borderMode=cv.BORDER_CONSTANT,
                    borderValue=0,
                )
            if proj_to_nir is not None:
                # NIR crop -> NIR full frame translation.
                tx = int(self._crop2.get("left", 0))
                ty = int(self._crop2.get("top", 0))
                T_crop_to_full = np.array(
                    [[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                nir_to_proj = np.linalg.inv(proj_to_nir)
                H_crop_to_proj = nir_to_proj @ T_crop_to_full
                warped = cv.warpPerspective(
                    src,
                    H_crop_to_proj,
                    (proj_w, proj_h),
                    flags=cv.INTER_LINEAR,
                    borderMode=cv.BORDER_CONSTANT,
                    borderValue=0,
                )
                hand_warped = cv.warpPerspective(
                    hand_src,
                    H_crop_to_proj,
                    (proj_w, proj_h),
                    flags=cv.INTER_LINEAR,
                    borderMode=cv.BORDER_CONSTANT,
                    borderValue=0,
                )
            else:
                warped = cv.resize(src, (proj_w, proj_h), interpolation=cv.INTER_LINEAR)
                hand_warped = cv.resize(
                    hand_src, (proj_w, proj_h), interpolation=cv.INTER_LINEAR
                )

            roi_mask = np.zeros((proj_h, proj_w), dtype=bool)
            roi = ov.get("proj_roi_xywh") if isinstance(ov, dict) else None
            if isinstance(roi, (list, tuple)) and len(roi) == 4:
                x, y, w, h = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
                if w > 0 and h > 0:
                    x0 = max(0, min(proj_w - 1, x))
                    y0 = max(0, min(proj_h - 1, y))
                    x1 = max(x0 + 1, min(proj_w, x + w))
                    y1 = max(y0 + 1, min(proj_h, y + h))
                    roi_mask[y0:y1, x0:x1] = True
            else:
                roi_mask[:, :] = True

            # Inverted rendering:
            # - outside ROI: black
            # - inside ROI default: white
            # - inside hand but not vein: green-only
            # - veins: white
            hand_area = (hand_warped > 0.5) & roi_mask
            veins = (warped > 0.5) & hand_area
            non_vein_hand = hand_area & (~veins)
            rgb = np.zeros((proj_h, proj_w, 3), dtype=np.uint8)
            rgb[roi_mask] = 255
            rgb[non_vein_hand] = 0
            rgb[..., 1][non_vein_hand] = 170
            rgb[veins] = 255
            return np.ascontiguousarray(rgb)
        except Exception as e:
            print(f"[Projector warp] {e}")
            return None

    @staticmethod
    def _mask_pose(mask_u8: np.ndarray):
        m = (np.asarray(mask_u8) > 127).astype(np.uint8)
        ys, xs = np.nonzero(m)
        if xs.size < 50:
            return None
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        pts = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
        pts -= np.array([cx, cy], dtype=np.float64)
        cov = (pts.T @ pts) / max(1, pts.shape[0])
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, np.argmax(evals)]
        angle = float(np.arctan2(major[1], major[0]))
        area = float(xs.size)
        scale = float(np.sqrt(area))
        return {"cx": cx, "cy": cy, "angle": angle, "scale": scale, "area": area}

    @staticmethod
    def _warp_mask_affine(mask01: np.ndarray, A: np.ndarray, out_shape):
        h, w = int(out_shape[0]), int(out_shape[1])
        return cv.warpAffine(
            np.ascontiguousarray(mask01.astype(np.float32)),
            A.astype(np.float32),
            (w, h),
            flags=cv.INTER_LINEAR,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=0,
        )

    @staticmethod
    def _mask_iou(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
        a = np.asarray(a_u8) > 127
        b = np.asarray(b_u8) > 127
        inter = np.count_nonzero(a & b)
        union = np.count_nonzero(a | b)
        if union == 0:
            return 0.0
        return float(inter) / float(union)

    def _stabilize_precision_lock_masks(self, current_hand_mask: np.ndarray):
        if current_hand_mask is None:
            return None
        ref_hand = self._precision_lock_ref_hand_mask
        ref_vein = self._precision_lock_ref_vein_mask
        ref_pose = self._mask_pose(ref_hand)
        cur_pose = self._mask_pose(current_hand_mask)
        if ref_pose is None or cur_pose is None:
            return None

        scale = cur_pose["scale"] / max(1e-6, ref_pose["scale"])
        dtheta = cur_pose["angle"] - ref_pose["angle"]
        while dtheta > np.pi:
            dtheta -= 2.0 * np.pi
        while dtheta < -np.pi:
            dtheta += 2.0 * np.pi
        tx = cur_pose["cx"] - ref_pose["cx"]
        ty = cur_pose["cy"] - ref_pose["cy"]
        shift = float(np.hypot(tx, ty))
        angle_deg = abs(float(np.degrees(dtheta)))

        if (
            shift > self._precision_lock_max_shift_px
            or angle_deg > self._precision_lock_max_angle_deg
            or scale < self._precision_lock_min_scale
            or scale > self._precision_lock_max_scale
        ):
            return None

        c = float(np.cos(dtheta))
        s = float(np.sin(dtheta))
        cx0, cy0 = ref_pose["cx"], ref_pose["cy"]
        cx1, cy1 = cur_pose["cx"], cur_pose["cy"]
        A = np.array(
            [
                [scale * c, -scale * s, cx1 - scale * c * cx0 + scale * s * cy0],
                [scale * s, scale * c, cy1 - scale * s * cx0 - scale * c * cy0],
            ],
            dtype=np.float64,
        )
        cur_h, cur_w = current_hand_mask.shape[:2]
        hand_warped = self._warp_mask_affine((ref_hand > 127).astype(np.float32), A, (cur_h, cur_w))
        vein_warped = self._warp_mask_affine(np.clip(ref_vein.astype(np.float32), 0.0, 1.0), A, (cur_h, cur_w))
        hand_u8 = (hand_warped > 0.5).astype(np.uint8) * 255
        iou = self._mask_iou(hand_u8, current_hand_mask)
        if iou < self._precision_lock_min_iou:
            return None
        return vein_warped.astype(np.float32), hand_u8

    def _precision_lock_is_stable(self, current_hand_mask: np.ndarray) -> bool:
        if current_hand_mask is None or self._precision_lock_ref_hand_mask is None:
            return False
        ref_pose = self._mask_pose(self._precision_lock_ref_hand_mask)
        cur_pose = self._mask_pose(current_hand_mask)
        if ref_pose is None or cur_pose is None:
            return False
        scale = cur_pose["scale"] / max(1e-6, ref_pose["scale"])
        dtheta = cur_pose["angle"] - ref_pose["angle"]
        while dtheta > np.pi:
            dtheta -= 2.0 * np.pi
        while dtheta < -np.pi:
            dtheta += 2.0 * np.pi
        shift = float(np.hypot(cur_pose["cx"] - ref_pose["cx"], cur_pose["cy"] - ref_pose["cy"]))
        angle_deg = abs(float(np.degrees(dtheta)))
        if (
            shift > self._precision_lock_max_shift_px
            or angle_deg > self._precision_lock_max_angle_deg
            or scale < self._precision_lock_min_scale
            or scale > self._precision_lock_max_scale
        ):
            return False
        return self._mask_iou(self._precision_lock_ref_hand_mask, current_hand_mask) >= self._precision_lock_min_iou

    def _detect_charuco_id_map(self, gray: np.ndarray, board, dictionary):
        charuco_corners = None
        charuco_ids = None
        if hasattr(cv.aruco, "CharucoDetector"):
            try:
                det = cv.aruco.CharucoDetector(board)
                out = det.detectBoard(gray)
                if out is not None and len(out) >= 2:
                    charuco_corners, charuco_ids = out[0], out[1]
            except Exception:
                charuco_corners, charuco_ids = None, None
        if charuco_corners is None:
            corners, ids, _ = cv.aruco.detectMarkers(gray, dictionary)
            if ids is not None and len(corners) > 0 and hasattr(cv.aruco, "interpolateCornersCharuco"):
                ok, charuco_corners, charuco_ids = cv.aruco.interpolateCornersCharuco(corners, ids, gray, board)
                if not ok:
                    charuco_corners, charuco_ids = None, None
        if charuco_corners is None or charuco_ids is None:
            return {}
        cc = np.asarray(charuco_corners, dtype=np.float32).reshape(-1, 2)
        ci = np.asarray(charuco_ids, dtype=np.int32).reshape(-1)
        out = {}
        for i in range(min(len(ci), len(cc))):
            out[int(ci[i])] = cc[i].astype(np.float64)
        return out

    def _show_projector_charuco_roi(self):
        if self._projector_window is None:
            return
        w = max(2, int(self._projector_window.width()))
        h = max(2, int(self._projector_window.height()))
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        ov = self._overlap_homographies
        roi = ov.get("proj_roi_xywh") if isinstance(ov, dict) else None
        if isinstance(roi, (list, tuple)) and len(roi) == 4:
            x, y, rw, rh = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            if rw > 1 and rh > 1:
                x0 = max(0, min(w - 1, x))
                y0 = max(0, min(h - 1, y))
                x1 = max(x0 + 1, min(w, x + rw))
                y1 = max(y0 + 1, min(h, y + rh))
                board_bgr, _, _ = build_charuco_board_image(x1 - x0, y1 - y0)
                canvas[y0:y1, x0:x1] = board_bgr[..., ::-1]
            else:
                board_bgr, _, _ = build_charuco_board_image(w, h)
                canvas = board_bgr[..., ::-1]
        else:
            board_bgr, _, _ = build_charuco_board_image(w, h)
            canvas = board_bgr[..., ::-1]
        self._projector_window.set_image_rgb(np.ascontiguousarray(canvas))

    def _start_precision_refine(self):
        if not self.projector_overlay_button.isChecked() or self._projector_window is None:
            raise RuntimeError("Projektor-Fenster muss aktiv sein.")
        ov = self._overlap_homographies
        if not isinstance(ov, dict) or ov.get("proj_to_nir") is None:
            raise RuntimeError("Bitte zuerst Bildregistrierung (ChArUco) durchführen.")
        self._projector_cycle_timer.stop()
        self._precision_refine_active = True
        self._precision_refine_nir_frames = []
        self._precision_refine_deadline_t = time.monotonic() + (float(self._precision_refine_timeout_ms) / 1000.0)
        self.precision_lock_button.setText("Präzision: FEINABGLEICH…")
        self._show_projector_charuco_roi()

    def _finish_precision_refine(self):
        if not self._precision_refine_active:
            return
        self._precision_refine_active = False
        ov = self._overlap_homographies
        try:
            proj_to_nir = np.asarray(ov.get("proj_to_nir"), dtype=np.float64).reshape(3, 3)
            proj_wh = ov.get("projector_wh")
            if not isinstance(proj_wh, (list, tuple)) or len(proj_wh) != 2:
                raise RuntimeError("Ungültige Projektorgröße in Homographien.")
            proj_w, proj_h = int(proj_wh[0]), int(proj_wh[1])
            board_bgr, board, dictionary = build_charuco_board_image(proj_w, proj_h)
            proj_map = build_projector_corner_map(board_bgr, board, dictionary)
            if len(proj_map) < 6:
                raise RuntimeError("ChArUco-Projektorkarte unvollständig.")
            best = {}
            for fr in self._precision_refine_nir_frames:
                g = fr if fr.ndim == 2 else cv.cvtColor(fr, cv.COLOR_RGB2GRAY)
                pts = self._detect_charuco_id_map(g, board, dictionary)
                if len(pts) > len(best):
                    best = pts
            if len(best) < 6:
                raise RuntimeError("Zu wenige ChArUco-Punkte am Arm erkannt.")
            ids = sorted(set(best.keys()) & set(proj_map.keys()))
            if len(ids) < 6:
                raise RuntimeError("Zu wenige gemeinsame ChArUco-Punkte.")
            proj_pts = np.stack([proj_map[i] for i in ids], axis=0).astype(np.float64).reshape(-1, 1, 2)
            exp_full = cv.perspectiveTransform(proj_pts, proj_to_nir).reshape(-1, 2)
            obs_full = np.stack([best[i] for i in ids], axis=0).astype(np.float64)
            tx = int(self._crop2.get("left", 0))
            ty = int(self._crop2.get("top", 0))
            exp_crop = exp_full - np.array([tx, ty], dtype=np.float64)
            obs_crop = obs_full - np.array([tx, ty], dtype=np.float64)
            A, _inliers = cv.estimateAffinePartial2D(
                obs_crop.astype(np.float32),
                exp_crop.astype(np.float32),
                method=cv.RANSAC,
                ransacReprojThreshold=3.0,
            )
            if A is None:
                raise RuntimeError("Lokale Arm-Affinität konnte nicht geschätzt werden.")
            self._precision_lock_affine_inv = np.asarray(A, dtype=np.float32)
            self._precision_lock_ref_hand_mask = (
                np.ascontiguousarray(self._latest_nir_hand_mask_cropped.copy())
                if self._latest_nir_hand_mask_cropped is not None
                else None
            )
            self._precision_lock_ref_vein_mask = None
            self.precision_lock_button.setText("Präzision: GESPERRT")
        except Exception as e:
            self._disable_precision_lock(str(e))
        finally:
            self._precision_refine_nir_frames = []
            self._ensure_projector_cycle_running()

    def _on_precision_lock_toggled(self, checked: bool):
        if checked:
            try:
                self._start_precision_refine()
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Präzisions-Lock", str(e))
                self.precision_lock_button.blockSignals(True)
                self.precision_lock_button.setChecked(False)
                self.precision_lock_button.blockSignals(False)
        else:
            self._precision_lock_ref_hand_mask = None
            self._precision_lock_ref_vein_mask = None
            self._precision_lock_affine_inv = None
            self._precision_refine_active = False
            self._precision_refine_nir_frames = []
            self.precision_lock_button.setText("Präzision sperren")
            self._ensure_projector_cycle_running()

    def _disable_precision_lock(self, reason: str):
        self._precision_lock_ref_hand_mask = None
        self._precision_lock_ref_vein_mask = None
        self._precision_lock_affine_inv = None
        self._precision_refine_active = False
        self._precision_refine_nir_frames = []
        self.precision_lock_button.blockSignals(True)
        self.precision_lock_button.setChecked(False)
        self.precision_lock_button.blockSignals(False)
        self.precision_lock_button.setText("Präzision sperren")
        print(f"[Precision lock] deaktiviert: {reason}")

    def _clear_projector_overlay(self):
        if self.projector_overlay_button.isChecked() and self._projector_window is not None:
            h = max(1, int(self._projector_window.height()))
            w = max(1, int(self._projector_window.width()))
            self._projector_window.set_image_rgb(np.zeros((h, w, 3), dtype=np.uint8))

    def _show_projector_white_roi(self):
        if not self.projector_overlay_button.isChecked() or self._projector_window is None:
            return
        h = max(1, int(self._projector_window.height()))
        w = max(1, int(self._projector_window.width()))
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        ov = self._overlap_homographies
        roi = ov.get("proj_roi_xywh") if isinstance(ov, dict) else None
        if isinstance(roi, (list, tuple)) and len(roi) == 4:
            x, y, rw, rh = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            if rw > 0 and rh > 0:
                x0 = max(0, min(w - 1, x))
                y0 = max(0, min(h - 1, y))
                x1 = max(x0 + 1, min(w, x + rw))
                y1 = max(y0 + 1, min(h, y + rh))
                rgb[y0:y1, x0:x1] = 255
        else:
            rgb[:, :] = 255
        self._projector_window.set_image_rgb(rgb)

    def _update_nir_raw_preview(self):
        if self._last_frame_nir is None:
            return
        c = self._crop2
        crop_tuple = (c["left"], c["right"], c["top"], c["bottom"])
        cropped = self._crop_nir_frame(self._last_frame_nir, crop_tuple)
        if cropped.size == 0:
            return
        self._set_label_nir(self.label_nir_raw, cropped)

    def _schedule_processed_nir_preview(self):
        """Debounced parameter change processing on latest live frame."""
        if self.projector_overlay_button.isChecked():
            return
        if self._last_frame_nir is None:
            return
        self._nir_preview_timer.stop()
        self._nir_preview_timer.start(220)

    def _update_nir_label(self):
        """Live raw preview + continuous latest-frame processed output."""
        self._update_nir_raw_preview()

    def _refresh_nir_preview(self):
        self._update_nir_raw_preview()
        self._schedule_processed_nir_preview()

    def _on_nir_test_capture(self):
        if self._last_frame_nir is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Einzelbild",
                "Kein NIR-Bild. Bitte „Start Live“ und kurz warten.",
            )
            return
        # Legacy button kept as manual trigger; processing is already live.
        self._nir_preview_timer.stop()
        self._emit_nir_pipeline_job()

    def _on_nir_test_clear(self):
        self._nir_rerun_pending = False
        self._nir_pipeline_busy = False
        self.label_nir_proc.clear()
        self.label_nir_proc.setText("Kein verarbeitetes Bild")
        self._clear_projector_overlay()

    def _on_toggle_crop_sliders(self, checked: bool):
        self.crop_container.setVisible(bool(checked))
        self.toggle_crop_button.setText(
            "Cam-Crop ausblenden" if checked else "Cam-Crop anzeigen"
        )

    def _capture_background(self):
        if self._last_frame_rgb is None and self._last_frame_nir is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Hintergrund",
                "Kein Bild verfügbar. Bitte Live starten und kurz warten.",
            )
            return
        self._bg_capture_pending = False
        self._bg_capture_rgb_frames = []
        self._bg_capture_nir_frames = []
        self._suppress_projector_until_foreground = True
        self._projector_cycle_timer.stop()
        self._show_projector_white_roi()
        self.bg_status_label.setText("Hintergrund: Aufnahme läuft…")
        QtCore.QTimer.singleShot(self._bg_capture_delay_ms, self._begin_background_frame_collection)

    def _begin_background_frame_collection(self):
        self._bg_capture_pending = True
        self._bg_capture_rgb_frames = []
        self._bg_capture_nir_frames = []
        self._show_projector_white_roi()
        # Fallback if streams are slow: finalize with whatever arrived.
        QtCore.QTimer.singleShot(
            max(600, self._bg_capture_delay_ms),
            self._force_finalize_background_capture,
        )

    def _try_finalize_background_capture(self):
        if not self._bg_capture_pending:
            return
        have_rgb = self._last_frame_rgb is None or (
            len(self._bg_capture_rgb_frames) >= self._bg_capture_frames_target
        )
        have_nir = self._last_frame_nir is None or (
            len(self._bg_capture_nir_frames) >= self._bg_capture_frames_target
        )
        if have_rgb and have_nir:
            self._finalize_background_capture()

    def _force_finalize_background_capture(self):
        if self._bg_capture_pending:
            self._finalize_background_capture()

    def _average_frame_stack(self, frames):
        if not frames:
            return None
        stack = np.stack(frames, axis=0).astype(np.float32)
        avg = np.mean(stack, axis=0)
        return np.ascontiguousarray(np.clip(avg, 0, 255).astype(np.uint8))

    def _finalize_background_capture(self):
        self._bg_capture_pending = False
        self._suppress_projector_until_foreground = False
        if self._last_frame_rgb is not None:
            rgb_avg = self._average_frame_stack(self._bg_capture_rgb_frames)
            if rgb_avg is None:
                rgb_avg = np.ascontiguousarray(self._last_frame_rgb).copy()
            self._bg_rgb = rgb_avg
            self._seg_worker.set_background(self._bg_rgb)
        if self._last_frame_nir is not None:
            nir_avg = self._average_frame_stack(self._bg_capture_nir_frames)
            if nir_avg is None:
                nir_avg = np.ascontiguousarray(self._last_frame_nir).copy()
            self._bg_nir = nir_avg
        self._bg_capture_rgb_frames = []
        self._bg_capture_nir_frames = []
        self._refresh_bg_status()
        if self._last_frame_nir is not None:
            self._update_nir_raw_preview()
            self._schedule_processed_nir_preview()
        self._ensure_projector_cycle_running()

    def _clear_background(self):
        self._bg_rgb = None
        self._bg_nir = None
        self._refresh_bg_status()
        self._seg_worker.clear_background()
        self._refresh_rgb_preview()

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

    @staticmethod
    def _crop_nir_frame(frame: np.ndarray, crop=(0, 0, 0, 0)) -> np.ndarray:
        """Apply Cam2 crop (left, right, top, bottom) to a full-sensor NIR frame."""
        left, right, top, bottom = crop
        if frame.size == 0:
            return frame
        h, w = frame.shape[:2]
        if left or right or top or bottom:
            left = min(int(left), w - 1)
            right = min(int(right), w - 1)
            top = min(int(top), h - 1)
            bottom = min(int(bottom), h - 1)
            x0 = left
            x1 = w - right
            y0 = top
            y1 = h - bottom
            if x1 > x0 and y1 > y0:
                return np.ascontiguousarray(frame[y0:y1, x0:x1])
        return np.ascontiguousarray(frame)

    @staticmethod
    def _set_label_nir(label: QtWidgets.QLabel, frame: np.ndarray):
        """Display NIR (already cropped or full frame), grayscale → RGB for QLabel."""
        if frame.size == 0:
            return
        if frame.ndim == 2:
            vis = np.stack([frame, frame, frame], axis=-1)
        elif frame.ndim == 3 and frame.shape[2] >= 3:
            vis = frame[:, :, :3]
        else:
            vis = frame
        vis = np.ascontiguousarray(vis, dtype=np.uint8)
        pix = QtGui.QPixmap.fromImage(_numpy_to_qimage(vis))
        pix = pix.scaled(
            label.size(),
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        label.setPixmap(pix)

    def _update_projector_window_title(self):
        w = self._projector_window
        if w is None:
            return
        w.setWindowTitle("Projektor: Venen-Maske (NIR, ChArUco-gemappt)")

    def _on_charuco_overlap_clicked(self):
        if not self._live_on:
            self.show_error("Zuerst „Start Live“ — beide Kameras brauchen aktuelle Bilder.")
            return
        self._charuco_restore_projector_checked = self.projector_overlay_button.isChecked()
        if not self._charuco_restore_projector_checked:
            self.projector_overlay_button.setChecked(True)
        QtCore.QTimer.singleShot(400, self._charuco_phase_place_pattern)

    def _charuco_phase_place_pattern(self):
        w = self._projector_window
        if w is None:
            self.show_error("Projektor-Fenster konnte nicht geöffnet werden.")
            return
        w.set_left_margin_px(0)
        QtCore.QTimer.singleShot(250, self._charuco_phase_show_board)

    def _charuco_phase_show_board(self):
        w = self._projector_window
        if w is None:
            return
        pw = max(320, int(w.width()))
        ph = max(240, int(w.height()))
        self._charuco_proj_wh = (pw, ph)
        board_bgr, _, _ = build_charuco_board_image(pw, ph)
        rgb = np.ascontiguousarray(board_bgr[..., ::-1])
        w.enter_charuco_mode(rgb)
        QtWidgets.QMessageBox.information(
            self,
            "ChArUco-Kalibrierung",
            "Muster im Vollbild prüfen (hell genug, scharf).\n\n"
            "OK wertet die zuletzt empfangenen RGB- und NIR-Vollbilder aus.",
        )
        self._charuco_phase_compute_and_restore()

    def _charuco_phase_compute_and_restore(self):
        pw, ph = self._charuco_proj_wh
        win = self._projector_window
        try:
            if self._last_frame_rgb is None or self._last_frame_nir is None:
                raise RuntimeError("Keine vollständigen Kamerabilder — kurz warten und erneut versuchen.")
            res = compute_overlap_calibration(
                np.ascontiguousarray(self._last_frame_rgb),
                np.ascontiguousarray(self._last_frame_nir),
                pw,
                ph,
            )
            self._crop1.update(res.crop1)
            self._crop2.update(res.crop2)
            self._sync_crop_ui_from_dict(self._crop1, self._crop_controls_1)
            self._sync_crop_ui_from_dict(self._crop2, self._crop_controls_2)
            self._on_seg_params_changed()
            self._overlap_homographies = {
                "projector_wh": [pw, ph],
                "proj_to_rgb": homography_to_list(res.proj_to_rgb_H),
                "proj_to_nir": homography_to_list(res.proj_to_nir_H),
                "mutual_corners": res.mutual_corner_count,
                "reproj_rms_rgb": res.reproj_rms_rgb,
                "reproj_rms_nir": res.reproj_rms_nir,
                "proj_roi_xywh": list(res.proj_roi_xywh),
            }
            QtWidgets.QMessageBox.information(
                self,
                "ChArUco-Kalibrierung",
                f"{res.mutual_corner_count} gemeinsame Punkte.\n"
                f"Reprojektion RMS: RGB {res.reproj_rms_rgb:.2f} px, NIR {res.reproj_rms_nir:.2f} px.\n\n"
                "Crops (gleiches Seitenverhältnis) gesetzt. "
                "„Einstellungen speichern“ legt Homographien und Crops in der JSON ab.",
            )
        except Exception as e:
            self.show_error(str(e))
        finally:
            if win is not None:
                win.leave_charuco_mode(0)
            if not self._charuco_restore_projector_checked:
                self.projector_overlay_button.setChecked(False)

    def _show_projector_fullscreen_on_configured_screen(self):
        """Place the projector window on the chosen monitor and make it fullscreen."""
        w = self._projector_window
        if w is None:
            return
        screens = QtGui.QGuiApplication.screens()
        if screens:
            idx = min(max(0, self._projector_screen_index), len(screens) - 1)
            w.setGeometry(screens[idx].geometry())
        w.set_left_margin_px(0)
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
            self._projector_display_rgb = None
            self._projector_next_rgb = None
            self._ensure_projector_cycle_running()
        else:
            self._projector_cycle_timer.stop()
            if self._projector_window is not None:
                self._projector_window.hide()
            if self.precision_lock_button.isChecked():
                self.precision_lock_button.setChecked(False)

    def _ensure_projector_cycle_running(self):
        if (
            self.projector_overlay_button.isChecked()
            and self._projector_window is not None
            and not self._bg_capture_pending
            and not self._precision_refine_active
        ):
            self._start_projector_white_phase()

    def _start_projector_white_phase(self):
        if not self.projector_overlay_button.isChecked() or self._projector_window is None:
            return
        if self._bg_capture_pending:
            self._show_projector_white_roi()
            return
        self._suppress_projector_until_foreground = True
        self._projector_white_phase_active = True
        self._projector_white_phase_started_at = time.monotonic()
        self._projector_white_rgb_frame = None
        self._projector_white_nir_frame = None
        self._projector_white_rgb_count = 0
        self._projector_white_nir_count = 0
        self._projector_white_rgb_accept_count = 0
        self._projector_white_nir_accept_count = 0
        self._show_projector_white_roi()
        QtCore.QTimer.singleShot(self._projector_cycle_white_ms, self._finish_projector_white_phase)

    def _finish_projector_white_phase(self):
        if not self.projector_overlay_button.isChecked() or self._projector_window is None:
            return
        have_rgb = self._last_frame_rgb is None or (
            self._projector_white_rgb_accept_count >= self._projector_white_required_frames
        )
        have_nir = self._last_frame_nir is None or (
            self._projector_white_nir_accept_count >= self._projector_white_required_frames
        )
        elapsed_ms = int((time.monotonic() - self._projector_white_phase_started_at) * 1000.0)
        if (not (have_rgb and have_nir)) and elapsed_ms < self._projector_cycle_white_max_ms:
            QtCore.QTimer.singleShot(self._projector_white_extend_ms, self._finish_projector_white_phase)
            return
        self._suppress_projector_until_foreground = False
        self._projector_white_phase_active = False
        if self._projector_next_rgb is not None:
            self._projector_display_rgb = np.ascontiguousarray(self._projector_next_rgb)
            self._projector_next_rgb = None
        if self._projector_display_rgb is not None:
            self._projector_window.set_image_rgb(self._projector_display_rgb)

        self._projector_cycle_anchor_t = time.monotonic()
        launched_processing = False
        if not self._nir_pipeline_busy:
            snap = self._snapshot_nir_pipeline_inputs(
                allow_suppressed=True,
                nir_full_frame=self._projector_white_nir_frame,
                rgb_full_frame=self._projector_white_rgb_frame,
            )
            if snap is not None:
                nir_u8, mask, kwargs = snap
                self._nir_pipeline_busy = True
                launched_processing = True
                self._debug_cycle_idx += 1
                self._debug_active_idx = self._debug_cycle_idx
                self._debug_save_cycle_inputs(
                    self._debug_cycle_idx,
                    self._projector_white_rgb_frame,
                    nir_u8,
                )
                self._request_nir_pipeline.emit(
                    np.ascontiguousarray(nir_u8),
                    np.ascontiguousarray(mask),
                    dict(kwargs),
                )
        self._projector_wait_for_processing = launched_processing
        if not launched_processing:
            self._schedule_next_projector_white_phase()

    def _schedule_next_projector_white_phase(self):
        if not self.projector_overlay_button.isChecked() or self._projector_window is None:
            return
        elapsed_ms = int((time.monotonic() - self._projector_cycle_anchor_t) * 1000.0)
        wait_ms = max(0, int(self._projector_cycle_interval_ms) - elapsed_ms)
        self._projector_cycle_timer.stop()
        self._projector_cycle_timer.start(wait_ms)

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

            QtCore.QMetaObject.invokeMethod(
                self._seg_worker,
                "stop",
                QtCore.Qt.BlockingQueuedConnection,
            )
            self._seg_thread.quit()
            self._seg_thread.wait(3000)

            self._nir_pipeline_thread.quit()
            self._nir_pipeline_thread.wait(5000)

            self.cam_thread1.shutdown()
            self.cam_thread2.shutdown()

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