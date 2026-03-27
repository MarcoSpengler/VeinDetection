# flake8: noqa
import copy
import os
import numpy as np
import cv2 as cv

# PyQt modules for GUI, images and Qt core functionality
from PyQt5 import QtWidgets, QtGui, QtCore

# Custom camera worker handling acquisition in a separate thread
from camera_worker import CameraWorker
from projector_overlap_calibration import (
    compute_overlap_calibration,
    homography_to_list,
    build_charuco_board_image,
)
from gui_persistent_config import config_file_path, load_gui_config, save_gui_config
from hand_segmentation import blend_overlay_rgb
from processing_pipeline import process_images
from initialization_controller import InitializationController
from nir_pipeline_controller import NirPipelineController
from projector_controller import ProjectorController
from settings_dialog import CameraSettingsDialog
from segmentation_worker import HandSegmentationWorker
from projector_window import _numpy_to_qimage, build_projector_notice_frame

#TODO: docstrings für eigene funktionen

def _nir_preview_with_mask_overlay(nir_gray: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    """
    RGB uint8 preview for QLabel (runs in pipeline thread or GUI).
    """
    g = np.ascontiguousarray(nir_gray, dtype=np.uint8)
    if g.ndim == 3:
        g = np.ascontiguousarray(g[:, :, 0])
    m_u8 = (np.clip(mask01.astype(np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([g, g, g], axis=-1)
    return blend_overlay_rgb(rgb, m_u8, color_rgb=(0, 255, 100), alpha=0.35)


def overlap_registration_valid(ov) -> bool:
    """Return whether ChArUco overlap data is present and usable.

    Expects ``overlap_homographies`` from the GUI JSON: both ``proj_to_rgb`` and
    ``proj_to_nir`` must be finite 3×3 matrices.

    :param ov: Config dict or ``None`` (typically ``overlap_homographies``).
    :returns: ``True`` if both homographies exist and are valid.
    """
    if not isinstance(ov, dict):
        return False
    try:
        for key in ("proj_to_rgb", "proj_to_nir"):
            m = ov.get(key)
            if m is None:
                return False
            a = np.asarray(m, dtype=np.float64).reshape(3, 3)
            if not np.isfinite(a).all():
                return False
        return True
    except Exception:
        return False


class NirPipelineWorker(QtCore.QObject):
    """
    Runs ``process_images`` off the GUI thread (Frangi / filters can take seconds).
    """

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


class CameraApp(QtWidgets.QWidget):
    """
    Main GUI for controlling and displaying two cameras.

    Heavy NIR vein processing runs in :py:class:`NirPipelineWorker` so the GUI thread stays responsive.

    Responsibilities:
    - Construct the graphical user interface
    - Start/stop live camera streaming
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
        self._nir_runtime_undistort_enabled = bool(
            self._gui_cfg.get("nir_runtime_undistort_enabled", False)
        )
        self._nir_runtime_camera_matrix = copy.deepcopy(
            self._gui_cfg.get("nir_runtime_camera_matrix")
        )
        self._nir_runtime_dist_coeffs = copy.deepcopy(
            self._gui_cfg.get("nir_runtime_dist_coeffs")
        )
        self._projector_window = None
        self._charuco_proj_wh = (0, 0)
        self._settings_dialog = None
        self._initialization_in_progress = False
        self._initialization_done = False
        self._boot_ready_ran = False
        self._app_closing = False
        self._init_controller = InitializationController(self)
        self._projector_controller = ProjectorController(self)
        self._nir_controller = NirPipelineController(self)

        # Last frames (for background capture) and reference backgrounds
        self._last_frame_rgb = None
        self._last_frame_nir = None
        self._bg_rgb = None
        self._bg_nir = None

        # ------------------------------------------------------------------
        # Control buttons for live view and recording
        # ------------------------------------------------------------------

        # Record format: Raw (SDK) or PNG (smaller files)
        self.record_format_combo = QtWidgets.QComboBox()
        self.record_format_combo.addItems(["Raw", "PNG"])
        self.record_format_combo.setToolTip("Raw: large uncompressed. PNG: compressed, smaller.")
        _fmt = self._gui_cfg["record_format"]
        _fi = self.record_format_combo.findText(_fmt)
        if _fi >= 0:
            self.record_format_combo.setCurrentIndex(_fi)

        self.hand_overlay_check = QtWidgets.QCheckBox("Hand-Overlay")
        self.hand_overlay_check.setChecked(bool(self._gui_cfg["hand_overlay"]))
        self.hand_overlay_check.setToolTip(
            "Hand-Maske auf der RGB-Vorschau. Differenz zum gespeicherten Leerbild."
        )

        self.bg_capture_button = QtWidgets.QPushButton("Hintergrund aufnehmen")
        self.bg_capture_button.setToolTip(
            "Szene ohne Hand/Gegenstand aufnehmen. Statisches Licht (z. B. Kegel) wird dann ignoriert."
        )
        self.bg_diff_spin = QtWidgets.QSpinBox()
        self.bg_diff_spin.setRange(5, 120)
        self.bg_diff_spin.setValue(int(self._gui_cfg["bg_diff_threshold"]))
        self.bg_diff_spin.setPrefix("Δ ")
        self.bg_diff_spin.setToolTip(
            "Schwellwert für die RGB-Leerbild-Differenz (höher = weniger empfindlich). "
            "NIR-Maske nutzt diesen Wert nicht."
        )

        self.bg_status_label = QtWidgets.QLabel("")
        self.bg_status_label.setMinimumWidth(320)
        self.bg_status_label.setWordWrap(True)

        self.initialize_button = QtWidgets.QPushButton("System initialisieren")
        self.initialize_button.setToolTip(
            "Startet Countdown (3…1) auf dem Projektor, dann Leerbild-Aufnahme. "
            "Ohne diesen Schritt läuft keine Venenerkennung."
        )

        self.charuco_main_button = QtWidgets.QPushButton("Bildregistrierung")
        self.charuco_main_button.setToolTip(
            "Kalibierungsobjekt (ChArUco) flach auf die Projektionsfläche legen, "
            "dann OK im Dialog drücken — anschließend wird die Registrierung ausgewertet."
        )

        self.charuco_overlap_button = QtWidgets.QPushButton("Bildregistrierung")
        self.charuco_overlap_button.setToolTip(
            "Projiziert ein ChArUco-Muster, schätzt Homographien Beamer→Kameras "
            "und setzt gemeinsame Crops (gleiches Seitenverhältnis) auf den sichtbaren Überlapp."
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
            "Nach Haar-Abzug: morphologisches Closing auf der Venen-Maske (Ellipse k×k). "
            "0 = aus, ≥3 verbindet kurze Lücken. Ungerade Kante wird erzwungen."
        )
        self.nir_vein_open_spin = QtWidgets.QSpinBox()
        self.nir_vein_open_spin.setRange(0, 31)
        self.nir_vein_open_spin.setValue(int(g.get("nir_vein_open", 0)))
        self.nir_vein_open_spin.setToolTip(
            "Nach Closing: Opening entfernt kleine weiße Inseln (Rausch-/Haarflecken). "
            "0 = aus, 3 = leicht; größere k können dünne Venen angreifen."
        )
        self.nir_vein_min_area_spin = QtWidgets.QSpinBox()
        self.nir_vein_min_area_spin.setRange(0, 5000)
        self.nir_vein_min_area_spin.setSingleStep(10)
        self.nir_vein_min_area_spin.setValue(int(g.get("nir_vein_min_area", 0)))
        self.nir_vein_min_area_spin.setToolTip(
            "Nach Opening: zusammenhängende Bereiche unter dieser Pixelzahl entfernen "
            "(kleine Reste). 0 = aus. Typisch 50–300 je nach Auflösung."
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
            self.nir_vein_open_spin,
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
        self.settings_button = QtWidgets.QPushButton("Einstellungen")
        self.settings_button.setToolTip("Weitere Parameter und Crops.")

        self.workflow_banner = QtWidgets.QLabel()
        self.workflow_banner.setWordWrap(True)
        self.workflow_banner.setVisible(False)
        self.workflow_banner.setStyleSheet(
            "font-size: 15px; font-weight: 600; padding: 12px 14px; "
            "background-color: #fff8e1; color: #3d3500; "
            "border: 1px solid #e0c96c; border-radius: 8px;"
        )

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

        # Apply style to buttons (no drop-shadow: on some systems it triggers heavy allocations / warnings).
        for btn in [
            self.initialize_button,
            self.bg_capture_button,
            self.charuco_main_button,
            self.charuco_overlap_button,
            self.toggle_crop_button,
            self.save_settings_button,
            self.nir_test_capture_button,
            self.nir_test_clear_button,
            self.settings_button,
        ]:
            btn.setStyleSheet(button_style)

        # ------------------------------------------------------------------
        # Connect button signals to application logic
        # ------------------------------------------------------------------
        self.charuco_main_button.clicked.connect(self._on_charuco_overlap_clicked)
        self.charuco_overlap_button.clicked.connect(self._on_charuco_overlap_clicked)
        self.toggle_crop_button.toggled.connect(self._on_toggle_crop_sliders)
        self.bg_capture_button.clicked.connect(self._capture_background)
        self.save_settings_button.clicked.connect(self._on_save_settings_clicked)
        self.nir_test_capture_button.clicked.connect(self._on_nir_test_capture)
        self.nir_test_clear_button.clicked.connect(self._on_nir_test_clear)
        self.settings_button.clicked.connect(self._open_settings_dialog)
        self.initialize_button.clicked.connect(self._on_initialize_clicked)

        # ------------------------------------------------------------------
        # Layout configuration
        # ------------------------------------------------------------------

        # Main toolbar: Bildregistrierung (nur ohne gespeicherte Registrierung), sonst System-Init / Re-Init, Einstellungen.
        button_layout = QtWidgets.QHBoxLayout()
        button_layout.addWidget(self.charuco_main_button)
        button_layout.addWidget(self.initialize_button)
        button_layout.addWidget(self.settings_button)
        button_layout.addStretch(1)
        self.record_format_combo.currentTextChanged.connect(self._on_record_format_changed)

        bg_layout = QtWidgets.QHBoxLayout()
        bg_layout.addWidget(self.bg_capture_button)
        bg_layout.addWidget(QtWidgets.QLabel("Schwellwert:"))
        bg_layout.addWidget(self.bg_diff_spin)
        bg_layout.addWidget(self.bg_status_label)
        bg_layout.addStretch(1)

        projector_align_layout = QtWidgets.QVBoxLayout()
        _reg_row = QtWidgets.QHBoxLayout()
        self._proj_reg_label = QtWidgets.QLabel("Projektor ↔ Kameras:")
        _reg_row.addWidget(self._proj_reg_label)
        _reg_row.addWidget(self.charuco_overlap_button)
        _reg_row.addStretch(1)
        projector_align_layout.addLayout(_reg_row)
        self._proj_reg_hint = QtWidgets.QLabel(
            "Erneute Kalibrierung: „Bildregistrierung“ starten (Live muss laufen), "
            "danach „Einstellungen speichern“."
        )
        self._proj_reg_hint.setWordWrap(True)
        projector_align_layout.addWidget(self._proj_reg_hint)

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
        _nir_add("Venen-Open k", self.nir_vein_open_spin)
        _nir_add("Venen min. px", self.nir_vein_min_area_spin)

        nir_pre_scroll = QtWidgets.QScrollArea()
        nir_pre_scroll.setWidgetResizable(True)
        nir_pre_scroll.setWidget(nir_pre_inner)
        nir_pre_scroll.setMinimumHeight(120)
        nir_pre_scroll.setMaximumHeight(220)

        nir_pre_layout = QtWidgets.QVBoxLayout()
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

        # Main layout: workflow hint, buttons, images, crop (frames are already 180°-corrected in worker)
        main_layout = QtWidgets.QVBoxLayout()
        main_layout.addWidget(self.workflow_banner)
        main_layout.addLayout(button_layout)
        main_layout.addLayout(image_layout)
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
        # Debug cycle image dumping disabled by default.
        self._debug_cycle_dump_enabled = False
        self._debug_cycle_dump_dir = os.path.join(self.output_dir, "debug_cycle")
        self._debug_cycle_idx = 0
        self._debug_active_idx = None
        os.makedirs(self._debug_cycle_dump_dir, exist_ok=True)
        self._bg_capture_pending = False
        self._bg_capture_frames_target = 4
        self._bg_capture_rgb_frames = []
        self._bg_capture_nir_frames = []
        self._bg_capture_delay_ms = 700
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

        self.bg_diff_spin.valueChanged.connect(self._on_seg_params_changed)
        self.hand_overlay_check.stateChanged.connect(self._on_seg_params_changed)
        self._settings_dialog = CameraSettingsDialog(
            parent=self,
            record_format_combo=self.record_format_combo,
            hand_overlay_check=self.hand_overlay_check,
            bg_layout=bg_layout,
            projector_align_layout=projector_align_layout,
            nir_pre_layout=nir_pre_layout,
            crop_container=self.crop_container,
            save_settings_button=self.save_settings_button,
        )
        self._refresh_bg_status()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """First time the main window is shown: sync status, then start cameras (avoids startup races)."""
        super().showEvent(event)
        if self._boot_ready_ran:
            return
        self._boot_ready_ran = True
        self._on_boot_ready()

    def _on_boot_ready(self) -> None:
        """Run once after the window is visible: status + cameras first; projector opens shortly after.

        Opening the projector fullscreen immediately can race with Qt screen geometry on Windows
        and trigger huge pixmap allocations; a short deferral is more stable.
        """
        self._refresh_bg_status()
        self.start_stream()
        QtCore.QTimer.singleShot(250, self._deferred_open_projector_after_boot)

    def _deferred_open_projector_after_boot(self) -> None:
        if self._app_closing:
            return
        self._open_projector_window()

    def _open_projector_window(self) -> None:
        """Show the fullscreen projector output (always used while the app runs)."""
        self._projector_controller.open_projector_window()

    def _show_projector_startup_notice(self) -> None:
        """Draw the idle message on the projector (registration or init still missing).

        Skips during countdown, background capture, or if the projector window is closed.
        """
        if self._projector_window is None:
            return
        if self._initialization_in_progress or self._bg_capture_pending:
            return
        if not overlap_registration_valid(self._overlap_homographies):
            msg = (
                "Bildregistrierung erforderlich\n"
                "Kalibierungsobjekt auf die Projektionsfläche legen,\n"
                "dann „Bildregistrierung“ und im Dialog OK"
            )
        else:
            msg = "System initialisieren\n(Leerbild für die Hand-Erkennung)"
        w = self._projector_window.width()
        h = self._projector_window.height()
        rgb = build_projector_notice_frame(w, h, msg)
        self._projector_window.set_image_rgb(rgb)

    def _on_initialize_clicked(self):
        if self._initialization_in_progress:
            return
        if not overlap_registration_valid(self._overlap_homographies):
            QtWidgets.QMessageBox.information(
                self,
                "Bildregistrierung erforderlich",
                "Keine gültige Projektor-Kalibrierung gespeichert.\n\n"
                "Kalibierungsobjekt auf die Projektionsfläche legen, „Bildregistrierung“ starten "
                "und im Dialog OK drücken — danach wird die Registrierung gespeichert.",
            )
            return
        self._initialization_in_progress = True
        self._initialization_done = False
        self._projector_cycle_timer.stop()
        self.start_stream()
        self._open_projector_window()
        self.initialize_button.setEnabled(False)
        QtCore.QTimer.singleShot(500, self._init_controller.start_boot_initialization)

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

    def _open_settings_dialog(self):
        if self._settings_dialog is None:
            return
        self._settings_dialog.open_dialog()

    def _start_boot_initialization(self):
        self._init_controller.start_boot_initialization()

    def _run_boot_countdown_step(self, value: int):
        self._init_controller.run_boot_countdown_step(value)

    def _show_projector_countdown(self, value: int):
        self._init_controller.show_projector_countdown(value)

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
            "nir_vein_open": int(self.nir_vein_open_spin.value()),
            "nir_vein_min_area": int(self.nir_vein_min_area_spin.value()),
            "nir_runtime_undistort_enabled": bool(self._nir_runtime_undistort_enabled),
            "nir_runtime_camera_matrix": copy.deepcopy(self._nir_runtime_camera_matrix),
            "nir_runtime_dist_coeffs": copy.deepcopy(self._nir_runtime_dist_coeffs),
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
        """When user changes format, update both workers."""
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
        self._projector_controller.apply_projector_preview(rgb)

    def _on_seg_error(self, msg: str):
        print(f"[SEG] {msg}")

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

    def stop_stream(self):
        """Stop live streaming on both cameras."""
        self.cam_thread1.stop_live()
        self.cam_thread2.stop_live()

        self._live_on = False

    # ------------------------------------------------------------------
    # Image display
    # ------------------------------------------------------------------
    def update_image1(self, frame: np.ndarray):
        """Update GUI image for camera 1 (RGB); frame is already 180°-corrected in the worker."""
        self._last_frame_rgb = np.ascontiguousarray(frame)
        self._projector_controller.on_rgb_frame(self._last_frame_rgb)
        if self._bg_capture_pending:
            self._bg_capture_rgb_frames.append(self._last_frame_rgb.copy())
            self._try_finalize_background_capture()
        self._seg_worker.publish_rgb(frame, self._segmentation_meta_rgb())
        if self._last_frame_nir is not None:
            self._update_nir_label()

    def update_image2(self, frame: np.ndarray):
        """Update GUI image for camera 2 (NIR); raw crop updates live; mask preview is Einzelbild-only."""
        self._last_frame_nir = np.ascontiguousarray(frame)
        self._projector_controller.on_nir_frame(self._last_frame_nir)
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
        return self._nir_controller.rgb_hand_mask_for_nir_preprocess(
            nir_hw, rgb_frame=rgb_frame, freeze_rgb=freeze_rgb
        )

    def _nir_pipeline_kwargs(self) -> dict:
        return self._nir_controller.nir_pipeline_kwargs()

    def _snapshot_nir_pipeline_inputs(
        self,
        *,
        allow_suppressed: bool = False,
        nir_full_frame: np.ndarray = None,
        rgb_full_frame: np.ndarray = None,
    ):
        return self._nir_controller.snapshot_nir_pipeline_inputs(
            allow_suppressed=allow_suppressed,
            nir_full_frame=nir_full_frame,
            rgb_full_frame=rgb_full_frame,
        )

    def _emit_nir_pipeline_job(self):
        self._nir_controller.emit_nir_pipeline_job()

    def _on_nir_preview_ready(self, vis: np.ndarray):
        self._nir_controller.on_nir_preview_ready(vis)

    def _on_nir_preview_error(self, msg: str):
        self._nir_controller.on_nir_preview_error(msg)

    def _on_nir_vein_mask_ready(self, vein_mask: np.ndarray):
        """Project the NIR crop mask into projector pixel coordinates."""
        self._debug_save_cycle_vein_mask(vein_mask)
        self._projector_controller.on_nir_mask_ready(vein_mask)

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

    def _project_vein_mask_to_projector_rgb(self, vein_mask: np.ndarray):
        ov = self._overlap_homographies
        try:
            proj_w = proj_h = 0
            proj_to_nir = None
            runtime_undistort = False
            if isinstance(ov, dict):
                proj_wh = ov.get("projector_wh")
                if isinstance(proj_wh, (list, tuple)) and len(proj_wh) == 2:
                    proj_w, proj_h = int(proj_wh[0]), int(proj_wh[1])
                p2n_key = "proj_to_nir"
                if self._nir_runtime_undistort_enabled and ov.get("proj_to_nir_undistorted") is not None:
                    p2n_key = "proj_to_nir_undistorted"
                    runtime_undistort = True
                p2n = ov.get(p2n_key)
                if p2n is not None:
                    proj_to_nir = np.asarray(p2n, dtype=np.float64).reshape(3, 3)
            if (proj_w <= 1 or proj_h <= 1) and self._projector_window is not None:
                proj_w = max(2, int(self._projector_window.width()))
                proj_h = max(2, int(self._projector_window.height()))
            if proj_w <= 1 or proj_h <= 1:
                return None

            src = np.clip(vein_mask.astype(np.float32), 0.0, 1.0)
            hand_src = self._latest_nir_hand_mask_cropped
            if hand_src is None:
                hand_src = np.full_like(src, 255, dtype=np.uint8)
            hand_src = (np.asarray(hand_src) > 127).astype(np.float32)

            if runtime_undistort:
                K = self._nir_runtime_camera_matrix
                D = self._nir_runtime_dist_coeffs
                if K is not None and D is not None and self._last_frame_nir is not None and self._last_frame_nir.size > 0:
                    try:
                        K = np.asarray(K, dtype=np.float64).reshape(3, 3)
                        D = np.asarray(D, dtype=np.float64).reshape(-1)
                        h_full, w_full = self._last_frame_nir.shape[:2]
                        tx = int(self._crop2.get("left", 0))
                        ty = int(self._crop2.get("top", 0))
                        cw = src.shape[1]
                        ch = src.shape[0]
                        full_vein = np.zeros((h_full, w_full), dtype=np.float32)
                        full_hand = np.zeros((h_full, w_full), dtype=np.float32)
                        x1 = min(w_full, tx + cw)
                        y1 = min(h_full, ty + ch)
                        sx1 = max(0, x1 - tx)
                        sy1 = max(0, y1 - ty)
                        if x1 > tx and y1 > ty:
                            full_vein[ty:y1, tx:x1] = src[:sy1, :sx1]
                            full_hand[ty:y1, tx:x1] = hand_src[:sy1, :sx1]
                        full_vein_u = cv.undistort(full_vein, K, D)
                        full_hand_u = cv.undistort(full_hand, K, D)
                        src = np.ascontiguousarray(full_vein_u[ty:y1, tx:x1])
                        hand_src = np.ascontiguousarray((full_hand_u[ty:y1, tx:x1] > 0.5).astype(np.float32))
                    except Exception as e:
                        print(f"[Projector undistort] {e}")
                        runtime_undistort = False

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

    def _clear_projector_overlay(self):
        self._projector_controller.clear_projector_overlay()

    def _show_projector_white_roi(self):
        self._projector_controller.show_projector_white_roi()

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
        self._nir_controller.schedule_processed_nir_preview()

    def _update_nir_label(self):
        """Live raw preview + continuous latest-frame processed output."""
        self._update_nir_raw_preview()

    def _refresh_nir_preview(self):
        self._nir_controller.refresh_nir_preview()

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
        self._nir_controller.clear_processed_preview()

    def _on_toggle_crop_sliders(self, checked: bool):
        self.crop_container.setVisible(bool(checked))
        self.toggle_crop_button.setText(
            "Cam-Crop ausblenden" if checked else "Cam-Crop anzeigen"
        )

    def _capture_background(self):
        if not self._initialization_in_progress and not overlap_registration_valid(self._overlap_homographies):
            QtWidgets.QMessageBox.information(
                self,
                "Bildregistrierung erforderlich",
                "Kalibierungsobjekt auf die Projektionsfläche legen, „Bildregistrierung“ starten "
                "und im Dialog OK drücken.",
            )
            return
        if self._last_frame_rgb is None and self._last_frame_nir is None:
            if self._initialization_in_progress:
                self.bg_status_label.setText("Initialisierung: warte auf Kamerabilder…")
                QtCore.QTimer.singleShot(300, self._capture_background)
            else:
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
        self._show_projector_white_roi()
        self._projector_cycle_timer.stop()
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
        if self._initialization_in_progress:
            self._initialization_in_progress = False
            self._initialization_done = True
        self._refresh_bg_status()
        if self._last_frame_nir is not None:
            self._update_nir_raw_preview()
            self._schedule_processed_nir_preview()
        self._projector_controller.ensure_projector_cycle_running()

    def _clear_background(self):
        self._bg_rgb = None
        self._bg_nir = None
        self._refresh_bg_status()
        self._seg_worker.clear_background()
        self._refresh_rgb_preview()

    def _refresh_workflow_banner(self) -> None:
        """Update the yellow step-by-step hint below the title bar."""
        if self._initialization_in_progress:
            self.workflow_banner.setVisible(True)
            self.workflow_banner.setText("Initialisierung läuft … Bitte den abgebildeten Bereich freihalten.")
            return
        reg_ok = overlap_registration_valid(self._overlap_homographies)
        if not reg_ok:
            self.workflow_banner.setVisible(True)
            self.workflow_banner.setText(
                "Bildregistrierung erforderlich — Kalibierungsobjekt flach auf die Projektionsfläche legen, "
                "„Bildregistrierung“ starten und im Dialog OK drücken."
            )
            return
        if not self._initialization_done:
            self.workflow_banner.setVisible(True)
            self.workflow_banner.setText(
                "System initialisieren — „System initialisieren“ wählen (Countdown auf dem Projektor, "
                "dann Leerbild für die Hand-Erkennung)."
            )
            return
        self.workflow_banner.setVisible(False)

    def _refresh_main_toolbar(self) -> None:
        """Show Bildregistrierung on the main bar only until overlap homographies are saved."""
        reg_ok = overlap_registration_valid(self._overlap_homographies)
        self.charuco_main_button.setVisible(not reg_ok)
        self.initialize_button.setVisible(reg_ok)
        self.charuco_overlap_button.setVisible(reg_ok)
        if reg_ok:
            if self._initialization_done:
                self.initialize_button.setText("Handerkennung re-initialisieren")
                self.initialize_button.setToolTip(
                    "Erneut Countdown und Leerbild-Aufnahme — z. B. nach Änderung der Szene oder Beleuchtung."
                )
            else:
                self.initialize_button.setText("System initialisieren")
                self.initialize_button.setToolTip(
                    "Startet Countdown (3…1) auf dem Projektor, dann Leerbild-Aufnahme. "
                    "Ohne diesen Schritt läuft keine Venenerkennung."
                )
        self._proj_reg_label.setVisible(reg_ok)
        self._proj_reg_hint.setVisible(reg_ok)

    def _refresh_bg_status(self) -> None:
        """Sync status line, workflow banner, init/background buttons, and idle projector text."""
        parts = []
        if self._bg_rgb is not None:
            parts.append("RGB")
        if self._bg_nir is not None:
            parts.append("NIR")
        reg_ok = overlap_registration_valid(self._overlap_homographies)
        self.initialize_button.setEnabled(reg_ok and not self._initialization_in_progress)
        self.bg_capture_button.setEnabled(reg_ok)
        if not reg_ok:
            self.bg_status_label.setText(
                "Bildregistrierung erforderlich — Kalibierungsobjekt auf die Projektionsfläche legen, "
                "dann „Bildregistrierung“ und im Dialog OK."
            )
        elif parts:
            self.bg_status_label.setText("Hintergrund: " + "+".join(parts))
        elif not self._initialization_done:
            self.bg_status_label.setText(
                "System initialisieren — Schaltfläche „System initialisieren“ (Leerbild für die Erkennung)."
            )
        else:
            self.bg_status_label.setText("Hintergrund: —")
        self._refresh_workflow_banner()
        self._refresh_main_toolbar()
        if (
            self._projector_window is not None
            and not self._initialization_in_progress
            and not self._bg_capture_pending
            and not self._initialization_done
        ):
            self._show_projector_startup_notice()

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

    def _on_charuco_overlap_clicked(self):
        if not self._live_on:
            self.show_error("Zuerst „Start Live“ — beide Kameras brauchen aktuelle Bilder.")
            return
        self._open_projector_window()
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
            save_ok, _ = self._persist_gui_settings()
            self._refresh_bg_status()
            QtWidgets.QMessageBox.information(
                self,
                "ChArUco-Kalibrierung",
                f"{res.mutual_corner_count} gemeinsame Punkte.\n"
                f"Reprojektion RMS: RGB {res.reproj_rms_rgb:.2f} px, NIR {res.reproj_rms_nir:.2f} px.\n\n"
                "Crops (gleiches Seitenverhältnis) gesetzt. "
                + ("Registrierung wurde automatisch gespeichert." if save_ok else "Auto-Speichern fehlgeschlagen."),
            )
        except Exception as e:
            self.show_error(str(e))
        finally:
            if win is not None:
                win.leave_charuco_mode(0)
            self._projector_controller.ensure_projector_cycle_running()

    def _ensure_projector_cycle_running(self):
        self._projector_controller.ensure_projector_cycle_running()

    def _start_projector_white_phase(self):
        self._projector_controller.start_projector_white_phase()

    def _finish_projector_white_phase(self):
        self._projector_controller.finish_projector_white_phase()

    def _schedule_next_projector_white_phase(self):
        self._projector_controller.schedule_next_projector_white_phase()

    def _on_projector_window_closed(self):
        self._projector_controller.on_projector_window_closed()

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
            self._app_closing = True
            self._projector_controller.stop_all_timers()
            self._nir_preview_timer.stop()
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
