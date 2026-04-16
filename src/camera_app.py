# flake8: noqa
import copy
import os
import time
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
from segmentation_worker import HandSegmentationWorker
from projector_window import _numpy_to_qimage, build_projector_banner_frame

# Stagger second camera live start after the first (USB bandwidth / IDS SDK stability on Windows).
_CAM2_START_LIVE_DELAY_MS = 1000
# Brief pauses around IDS ``get_cam`` / open (enumeration → open, then open → open) to reduce GC_ERR_ACCESS.
_CAM_OPEN_SETTLE_S = 0.4
_CAM_OPEN_STAGGER_S = 0.5


def _nir_preview_with_mask_overlay(nir_gray: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    """
    Build an RGB uint8 preview with a semi-transparent vein mask overlay.

    :param nir_gray: Single-channel NIR image ``(H, W)`` or ``(H, W, 1)``, typically uint8.
    :type nir_gray: numpy.ndarray
    :param mask01: Vein mask with values in ``[0, 1]``, same height/width as ``nir_gray``.
    :type mask01: numpy.ndarray

    :returns: RGB uint8 array ``(H, W, 3)`` suitable for QLabel pixmap display.
    :rtype: numpy.ndarray
    """
    g = np.ascontiguousarray(nir_gray, dtype=np.uint8)
    if g.ndim == 3:
        g = np.ascontiguousarray(g[:, :, 0])
    m_u8 = (np.clip(mask01.astype(np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([g, g, g], axis=-1)
    return blend_overlay_rgb(rgb, m_u8, color_rgb=(0, 255, 100), alpha=0.35)


class NirPipelineWorker(QtCore.QObject):
    """
    Run :py:func:`processing_pipeline.process_images` off the GUI thread (Frangi / filters can take seconds).

    PyQt signals: ``preview_ready`` (RGB preview ``numpy.ndarray``), ``vein_mask_ready`` (float32 mask),
    ``error_occurred`` (error string on exceptions).
    """

    preview_ready = QtCore.pyqtSignal(np.ndarray)
    vein_mask_ready = QtCore.pyqtSignal(np.ndarray)
    error_occurred = QtCore.pyqtSignal(str)

    @QtCore.pyqtSlot(np.ndarray, np.ndarray, object)
    def run(self, nir_u8: np.ndarray, mask: np.ndarray, kwargs: dict):
        """
        Compute the vein mask and RGB preview, then emit signals.

        :param nir_u8: NIR image as uint8.
        :type nir_u8: numpy.ndarray
        :param mask: Mask passed to :py:func:`processing_pipeline.process_images`.
        :type mask: numpy.ndarray
        :param kwargs: Additional keyword arguments for :py:func:`processing_pipeline.process_images`.
        :type kwargs: dict
        """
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

    Heavy NIR vein processing runs in :py:class:`camera_app.NirPipelineWorker` so the GUI thread stays responsive.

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

        :param cam_manager: Camera manager responsible for handling connected cameras.
        :type cam_manager: object
        :param parent: Optional Qt parent widget.
        :type parent: PyQt5.QtWidgets.QWidget or None, optional
        """
        super().__init__(parent)

        self._gui_cfg = load_gui_config()
        self._projector_screen_index = int(self._gui_cfg["projector_screen_index"])
        self._cam_worker_config1 = copy.deepcopy(self._gui_cfg["cam1"])
        self._cam_worker_config2 = copy.deepcopy(self._gui_cfg["cam2"])

        # Window configuration
        self.setWindowTitle("Venenanzeige")
        self.setObjectName("cameraAppRoot")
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
        # Image display: left column = RGB (top) + NIR raw (bottom); right = processed NIR, full stack height
        # ------------------------------------------------------------------
        preview_w = 620
        preview_stack_h = 720
        self._preview_w = preview_w
        self._preview_stack_h = preview_stack_h
        # Inner margin for „Berechnete Venendarstellung“ so the pixmap stays inside the frame.
        self._nir_proc_pad = 10
        preview_gap = 6
        preview_half_h = (preview_stack_h - preview_gap) // 2
        _caption_style = (
            "color: #153050; font-weight: 600; font-size: 13px; padding: 2px 4px;"
        )
        _preview_frame_style = """
            QLabel#cameraPreview {
                border: 3px solid #f8fbff;
                border-radius: 14px;
                background-color: rgba(255, 255, 255, 0.45);
            }
        """
        self._gui_panel_style = """
            QWidget#topBar {
                background-color: rgba(255, 255, 255, 0.55);
                border: 2px solid #f0f7ff;
                border-radius: 14px;
            }
            QWidget#hintBar {
                background-color: #ffffff;
                border: 2px solid #e8eef5;
                border-radius: 12px;
            }
            QWidget#hintBar QLabel#hintStatus {
                background-color: transparent;
                border: none;
                color: #1a2a3d;
                font-size: 15px;
                font-weight: 500;
                padding: 10px 14px;
            }
        """
        self.setStyleSheet(
            "#cameraAppRoot { background-color: #b8d4f0; }"
            + _preview_frame_style
            + self._gui_panel_style
        )

        self.caption_rgb = QtWidgets.QLabel("Farbbild")
        self.caption_rgb.setStyleSheet(_caption_style)
        self.caption_rgb.setAlignment(QtCore.Qt.AlignHCenter)

        self.label_rgb = QtWidgets.QLabel("Kein Bild")
        self.label_rgb.setObjectName("cameraPreview")
        self.label_rgb.setFixedSize(preview_w, preview_half_h)
        self.label_rgb.setAlignment(QtCore.Qt.AlignCenter)
        self.label_rgb.setToolTip("RGB (Cam 1)")

        self.label_nir_raw = QtWidgets.QLabel("Kein Bild")
        self.label_nir_raw.setObjectName("cameraPreview")
        self.label_nir_raw.setFixedSize(preview_w, preview_half_h)
        self.label_nir_raw.setAlignment(QtCore.Qt.AlignCenter)
        self.label_nir_raw.setToolTip("NIR unverarbeitet (Cam 2)")

        self.caption_nir_raw = QtWidgets.QLabel("Infrarotbild")
        self.caption_nir_raw.setStyleSheet(_caption_style)
        self.caption_nir_raw.setAlignment(QtCore.Qt.AlignHCenter)

        self.caption_nir_proc = QtWidgets.QLabel("Berechnete Venendarstellung")
        self.caption_nir_proc.setStyleSheet(_caption_style)
        self.caption_nir_proc.setAlignment(QtCore.Qt.AlignHCenter)

        self.label_nir_proc = QtWidgets.QLabel("")
        self.label_nir_proc.setObjectName("cameraPreview")
        self.label_nir_proc.setAlignment(QtCore.Qt.AlignCenter)
        self.label_nir_proc.setScaledContents(False)
        self.label_nir_proc.setToolTip(
            "Ergebnis der Venenverarbeitung (nach Initialisierung; kein Dauer-Live)."
        )

        self._nir_proc_box = QtWidgets.QWidget()
        _nir_proc_box_layout = QtWidgets.QVBoxLayout(self._nir_proc_box)
        _nir_proc_box_layout.setContentsMargins(0, 0, 0, 0)
        _nir_proc_box_layout.setSpacing(0)
        _nir_proc_box_layout.addWidget(self.label_nir_proc)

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
        self._projector_startup_banner_active = False
        self._charuco_proj_wh = (0, 0)
        self._initialization_in_progress = False
        self._initialization_done = False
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

        self.bg_diff_spin = QtWidgets.QSpinBox()
        self.bg_diff_spin.setRange(5, 120)
        self.bg_diff_spin.setValue(int(self._gui_cfg["bg_diff_threshold"]))
        self.bg_diff_spin.setPrefix("Δ ")
        self.bg_diff_spin.setToolTip(
            "Schwellwert für die RGB-Leerbild-Differenz (höher = weniger empfindlich). "
            "NIR-Maske nutzt diesen Wert nicht."
        )

        self.bg_status_label = QtWidgets.QLabel("")
        self.bg_status_label.setObjectName("hintStatus")
        self.bg_status_label.setMinimumWidth(320)
        self.bg_status_label.setWordWrap(True)

        self.initialize_button = QtWidgets.QPushButton("Kameras initialisieren")
        self.initialize_button.setToolTip(
            "Zählt auf dem Projektor runter. Halten Sie den Bereich frei — danach wird ein "
            "Referenzbild ohne Hand gespeichert, damit die Software die Hand erkennen kann."
        )

        self.projector_overlay_button = QtWidgets.QPushButton("Venenprojektion aus")
        self.projector_overlay_button.setCheckable(True)
        self.projector_overlay_button.setVisible(False)
        self.projector_overlay_button.setToolTip(
            "Venen auf dem Projektor ein- oder ausschalten. Aus: weiße Fläche bleibt sichtbar, "
            "Fenster bleibt im Vollbild."
        )

        self.charuco_registration_button = QtWidgets.QPushButton("Projektion ausrichten")
        self.charuco_registration_button.setToolTip(
            "Nur nötig, wenn die Venen auf dem Arm und die Projektion nicht übereinstimmen. "
            "Kalibrierblatt auf die Fläche legen und den Anweisungen folgen."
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
            self.initialize_button,
            self.projector_overlay_button,
            self.charuco_registration_button,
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
        self.projector_overlay_button.toggled.connect(self._on_projector_toggled)
        self.sync_vein_projection_button_label()
        self.charuco_registration_button.clicked.connect(self._on_charuco_overlap_clicked)
        self.initialize_button.clicked.connect(self._on_initialize_clicked)

        # ------------------------------------------------------------------
        # Layout configuration
        # ------------------------------------------------------------------

        # Top bar: links Initialisierung + Venen-Toggle (wenn bereit), rechts Projektion ausrichten
        button_layout = QtWidgets.QHBoxLayout()
        button_layout.setSpacing(12)
        button_layout.setContentsMargins(14, 12, 14, 12)
        button_layout.addWidget(self.initialize_button)
        button_layout.addWidget(self.projector_overlay_button)
        button_layout.addStretch(1)
        button_layout.addWidget(self.charuco_registration_button)
        top_bar = QtWidgets.QWidget()
        top_bar.setObjectName("topBar")
        top_bar.setLayout(button_layout)
        self.record_format_combo.currentTextChanged.connect(self._on_record_format_changed)

        nir_pre_inner = QtWidgets.QWidget(self)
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
        nir_pre_inner.hide()

        # Previews: stacked RGB + NIR raw (left); processed NIR full height (right)
        left_preview_col = QtWidgets.QVBoxLayout()
        left_preview_col.setSpacing(4)
        left_preview_col.setContentsMargins(0, 0, 0, 0)
        left_preview_col.addWidget(self.caption_rgb)
        left_preview_col.addWidget(self.label_rgb)
        left_preview_col.addSpacing(preview_gap)
        left_preview_col.addWidget(self.label_nir_raw)
        left_preview_col.addWidget(self.caption_nir_raw)
        left_preview_col.addStretch(0)

        left_preview_wrap = QtWidgets.QWidget()
        left_preview_wrap.setLayout(left_preview_col)

        right_preview_col = QtWidgets.QVBoxLayout()
        right_preview_col.setSpacing(4)
        right_preview_col.setContentsMargins(0, 0, 0, 0)
        right_preview_col.addWidget(self.caption_nir_proc)
        right_preview_col.addWidget(self._nir_proc_box, 0, QtCore.Qt.AlignHCenter)
        right_preview_col.addStretch(0)

        right_preview_wrap = QtWidgets.QWidget()
        right_preview_wrap.setLayout(right_preview_col)

        image_layout = QtWidgets.QHBoxLayout()
        image_layout.setSpacing(18)
        image_layout.setContentsMargins(12, 8, 12, 12)
        image_layout.addWidget(left_preview_wrap)
        image_layout.addWidget(right_preview_wrap)
        image_layout.addStretch(1)

        # ------------------------------------------------------------------
        # Crop sliders: 4 per camera (left, right, top, bottom), value in px
        # ------------------------------------------------------------------
        self._crop_sliders_1, self._crop_controls_1 = self._make_crop_panel("Cam1 (RGB)", self._crop1)
        self._crop_sliders_2, self._crop_controls_2 = self._make_crop_panel("Cam2 (NIR)", self._crop2)

        crop_row = QtWidgets.QHBoxLayout()
        crop_row.addLayout(self._crop_sliders_1)
        crop_row.addLayout(self._crop_sliders_2)

        self.crop_container = QtWidgets.QWidget(self)
        self.crop_container.setLayout(crop_row)
        self.crop_container.hide()

        # Main layout: buttons, status line, previews (NIR/crop tuning widgets exist but stay hidden)
        main_layout = QtWidgets.QVBoxLayout()
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.addWidget(top_bar)
        hint_inner = QtWidgets.QHBoxLayout()
        hint_inner.setContentsMargins(10, 6, 10, 6)
        hint_inner.addWidget(self.bg_status_label, 1)
        self.hint_bar = QtWidgets.QWidget()
        self.hint_bar.setObjectName("hintBar")
        self.hint_bar.setLayout(hint_inner)
        main_layout.addWidget(self.hint_bar)
        main_layout.addLayout(image_layout)
        self.setLayout(main_layout)

        self._hide_internal_tuning_widgets()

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

        time.sleep(_CAM_OPEN_SETTLE_S)
        self.cam1 = self.cam_manager.get_cam(self.cam_id1)
        time.sleep(_CAM_OPEN_STAGGER_S)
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
        self.projector_overlay_button.toggled.connect(self._on_seg_params_changed)
        # Live-Kameras sofort; Leerbild + Freigabe der Erkennung nur nach „System initialisieren“.
        self._update_main_flow_ui()
        QtCore.QTimer.singleShot(0, self.start_stream)
        QtCore.QTimer.singleShot(900, self._ensure_projector_on_and_sync_flow)

    def sync_vein_projection_button_label(self) -> None:
        """
        Set the vein-projection toggle label to the next user action (on vs. off).

        When projection is on, the button reads “aus” (turn off); when off, “an” (turn on).
        """
        if not self.projector_overlay_button.isVisible():
            return
        if self.projector_overlay_button.isChecked():
            self.projector_overlay_button.setText("Venenprojektion aus")
        else:
            self.projector_overlay_button.setText("Venenprojektion an")

    def _update_vein_projection_button_visibility(self) -> None:
        """
        Show or hide the vein-projection toggle based on calibration and capture state.

        The control is visible only when overlap registration exists, a reference background
        is stored, live streaming is on, and boot initialization is not running.
        """
        ready = (
            self._has_overlap_registration()
            and self._bg_rgb is not None
            and self._live_on
            and not self._initialization_in_progress
        )
        was_visible = self.projector_overlay_button.isVisible()
        self.projector_overlay_button.setVisible(ready)
        if ready and not was_visible:
            # Beim ersten Einblenden: Venenprojektion standardmäßig an
            self.projector_overlay_button.setChecked(True)
        self.sync_vein_projection_button_label()

    def _refit_nir_proc_preview_box(self) -> None:
        """
        Size the processed-NIR preview frame to match the stacked RGB + NIR column height.

        Applies inner padding so the pixmap stays inside the styled frame.
        """
        pad = int(self._nir_proc_pad)
        box_w, box_h = self._preview_w, self._preview_stack_h
        inner_w = max(1, box_w - 2 * pad)
        inner_h = max(1, box_h - 2 * pad)
        lay = self._nir_proc_box.layout()
        if lay is not None:
            lay.setContentsMargins(pad, pad, pad, pad)
        self._nir_proc_box.setFixedSize(box_w, box_h)
        self.label_nir_proc.setFixedSize(inner_w, inner_h)

    def _update_nir_proc_panel_visibility(self) -> None:
        """
        Show or hide the processed-NIR preview panel.

        The panel is shown only after boot initialization (reference capture) has completed.
        """
        show = self._initialization_done
        self.caption_nir_proc.setVisible(show)
        self._nir_proc_box.setVisible(show)
        if not show:
            self.label_nir_proc.clear()
            self.label_nir_proc.setText("")
        else:
            self._refit_nir_proc_preview_box()

    def _hide_internal_tuning_widgets(self) -> None:
        """
        Hide widgets that remain in the object tree for config and pipeline use only.

        Recording format, overlay, and background-difference controls stay functional but are not shown.
        """
        for w in (
            self.record_format_combo,
            self.hand_overlay_check,
            self.bg_diff_spin,
        ):
            w.setParent(self)
            w.hide()

    def _has_overlap_registration(self) -> bool:
        """
        Return whether a valid projector-to-NIR homography is stored in GUI config.

        :returns: ``True`` if ``proj_to_nir`` is present and can be reshaped to 3×3 float64.
        :rtype: bool
        """
        ov = self._overlap_homographies
        if not isinstance(ov, dict):
            return False
        p2n = ov.get("proj_to_nir")
        if p2n is None:
            return False
        try:
            np.asarray(p2n, dtype=np.float64).reshape(3, 3)
        except Exception:
            return False
        return True

    def _refresh_projector_startup_banner(self) -> None:
        """
        Update the projector fullscreen image with setup/alignment banners when applicable.

        Clears the banner and resumes the normal cycle once overlap exists and a background is stored.
        """
        if not self._projector_startup_banner_active or self._projector_window is None:
            return
        w = max(1, int(self._projector_window.width()))
        h = max(1, int(self._projector_window.height()))
        if not self._has_overlap_registration():
            rgb = build_projector_banner_frame(
                w, h, "AUSRICHTUNG OFFEN", "Bitte am PC: Projektion ausrichten"
            )
        elif self._bg_rgb is None:
            rgb = build_projector_banner_frame(
                w,
                h,
                "EINRICHTUNG",
                'Bereich freihalten und "Kameras initialisieren" auswaehlen',
            )
        else:
            self._projector_startup_banner_active = False
            self._projector_controller.ensure_projector_cycle_running()
            return
        self._projector_window.set_image_rgb(rgb)

    def _update_main_flow_ui(self) -> None:
        """
        Synchronize initialize-button text, projector banner state, and related panels.

        Updates background hint text, vein-projection visibility, and processed-NIR visibility.
        """
        has_reg = self._has_overlap_registration()
        self.initialize_button.setVisible(has_reg)
        if has_reg:
            if self._bg_rgb is None:
                self.initialize_button.setText("Kameras initialisieren")
            else:
                self.initialize_button.setText("Kameras erneut initialisieren")
        if self._initialization_in_progress:
            self._projector_startup_banner_active = False
        else:
            need_banner = (not has_reg) or (has_reg and self._bg_rgb is None)
            self._projector_startup_banner_active = need_banner
        self._refresh_bg_status()
        self._update_vein_projection_button_visibility()
        self._update_nir_proc_panel_visibility()

    def _ensure_projector_on_and_sync_flow(self) -> None:
        """
        One-shot startup hook: refresh flow UI, ensure projection toggle is on, refresh banner if needed.
        """
        self._update_main_flow_ui()
        if not self.projector_overlay_button.isChecked():
            self.projector_overlay_button.setChecked(True)
        self.sync_vein_projection_button_label()
        if self._projector_startup_banner_active:
            self._projector_cycle_timer.stop()
            self._refresh_projector_startup_banner()

    def _on_initialize_clicked(self):
        """
        Start boot initialization: ensure live stream and projector overlay, then countdown capture.

        No-op if initialization is already running or overlap registration is missing.
        """
        if self._initialization_in_progress:
            return
        if not self._has_overlap_registration():
            return
        self._projector_startup_banner_active = False
        self.start_stream()
        if not self.projector_overlay_button.isChecked():
            self.projector_overlay_button.setChecked(True)
        self.initialize_button.setEnabled(False)
        QtCore.QTimer.singleShot(500, self._init_controller.start_boot_initialization)

    def _persist_gui_settings(self):
        """
        Write current GUI state to disk.

        :returns: ``(ok, err_msg)``; ``err_msg`` is empty on success.
        :rtype: tuple[bool, str]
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
        """
        Assemble the full GUI/camera configuration dict for persistence.

        :returns: Keys match :py:func:`gui_persistent_config.save_gui_config` / ``gui_config.json`` schema.
        :rtype: dict
        """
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
            "show_crop_panel": bool(self._gui_cfg.get("show_crop_panel", False)),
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
        """
        Bidirectionally sync a ``QSlider`` and ``QSpinBox`` and invoke ``on_val`` on change.

        :param slider: Horizontal crop slider.
        :type slider: PyQt5.QtWidgets.QSlider
        :param spinbox: Paired integer spin box.
        :type spinbox: PyQt5.QtWidgets.QSpinBox
        :param on_val: Called as ``on_val(int_value)`` when either control changes.
        :type on_val: callable
        """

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

        :param title: Group box title (e.g. camera label).
        :type title: str
        :param crop_dict: In/out dict with keys ``left``, ``right``, ``top``, ``bottom`` (pixels).
        :type crop_dict: dict

        :returns: ``(layout, controls)`` where ``controls`` maps each side to
            ``{"slider": QSlider, "spin": QSpinBox}``.
        :rtype: tuple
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
        """
        Apply ``crop_dict`` edge values to the paired slider/spin controls (GUI thread).

        :param crop_dict: Keys ``left``, ``right``, ``top``, ``bottom`` with pixel counts.
        :type crop_dict: dict
        :param controls: Same keys mapping to ``{"slider": QSlider, "spin": QSpinBox}``.
        :type controls: dict
        """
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

    def _segmentation_meta_rgb(self) -> dict:
        """
        Build metadata for RGB hand segmentation (crop, diff threshold, overlay flag).

        Background images are held on :py:class:`segmentation_worker.HandSegmentationWorker` via ``set_background``.

        :returns: Keys include ``crop1``, ``diff_threshold``, ``overlay``, and ``projector`` (disabled here).
        :rtype: dict
        """
        return {
            "crop1": {k: int(v) for k, v in self._crop1.items()},
            "diff_threshold": int(self.bg_diff_spin.value()),
            "overlay": self.hand_overlay_check.isChecked(),
            # Projector output is generated from the NIR vein mask using ChArUco homography.
            "projector": False,
        }

    def _on_seg_params_changed(self, *_args):
        """
        Re-run RGB segmentation and refresh NIR previews when parameters or crops change.

        Updates record crops on both camera workers and republishes the last RGB frame when available.
        """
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
        """
        Slot: show RGB preview from the hand-segmentation worker on the main RGB label.

        :param rgb: RGB uint8 image (non-empty).
        :type rgb: numpy.ndarray
        """
        if rgb.size == 0:
            return
        self._set_label_rgb(self.label_rgb, rgb)

    def _apply_projector_preview(self, rgb: np.ndarray):
        """
        Slot: forward projector preview RGB to :py:class:`projector_controller.ProjectorController`.

        :param rgb: RGB frame for the projector preview path.
        :type rgb: numpy.ndarray
        """
        self._projector_controller.apply_projector_preview(rgb)

    def _on_seg_error(self, msg: str):
        """
        Log a hand-segmentation worker error to the console.

        :param msg: Error message from the worker.
        :type msg: str
        """
        print(f"[SEG] {msg}")

    # ------------------------------------------------------------------
    # Live streaming control
    # ------------------------------------------------------------------
    def start_stream(self):
        """
        Start live streaming on both cameras.

        Camera 2 is started after ``_CAM2_START_LIVE_DELAY_MS`` ms to reduce initialization
        conflicts or hardware load peaks.
        """
        self.cam_thread1.start_live()
        QtCore.QTimer.singleShot(_CAM2_START_LIVE_DELAY_MS, self.cam_thread2.start_live)

        self._live_on = True
        self._update_vein_projection_button_visibility()

    # ------------------------------------------------------------------
    # Image display
    # ------------------------------------------------------------------
    def update_image1(self, frame: np.ndarray):
        """
        Slot: update camera 1 (RGB) preview and forward frames to segmentation and projector logic.

        :param frame: RGB frame; orientation is already corrected in the camera worker.
        :type frame: numpy.ndarray
        """
        self._last_frame_rgb = np.ascontiguousarray(frame)
        self._projector_controller.on_rgb_frame(self._last_frame_rgb)
        if self._bg_capture_pending:
            self._bg_capture_rgb_frames.append(self._last_frame_rgb.copy())
            self._try_finalize_background_capture()
        self._seg_worker.publish_rgb(frame, self._segmentation_meta_rgb())
        if self._last_frame_nir is not None:
            self._update_nir_label()

    def update_image2(self, frame: np.ndarray):
        """
        Slot: update camera 2 (NIR) preview and forward frames to projector logic.

        :param frame: NIR frame from the worker.
        :type frame: numpy.ndarray
        """
        self._last_frame_nir = np.ascontiguousarray(frame)
        self._projector_controller.on_nir_frame(self._last_frame_nir)
        if self._bg_capture_pending:
            self._bg_capture_nir_frames.append(self._last_frame_nir.copy())
            self._try_finalize_background_capture()
        self._update_nir_label()

    def _snapshot_nir_pipeline_inputs(
        self,
        *,
        allow_suppressed: bool = False,
        nir_full_frame: np.ndarray = None,
        rgb_full_frame: np.ndarray = None,
    ):
        """
        Delegate to :py:meth:`nir_pipeline_controller.NirPipelineController.snapshot_nir_pipeline_inputs`.

        :param allow_suppressed: If true, skip the "initialization not done" gate (see controller).
        :type allow_suppressed: bool, optional
        :param nir_full_frame: Full NIR frame; default is the app's last NIR frame.
        :type nir_full_frame: numpy.ndarray or None, optional
        :param rgb_full_frame: Full RGB frame; default is the app's last RGB frame.
        :type rgb_full_frame: numpy.ndarray or None, optional

        :returns: Same as the controller method (``(nir_crop_u8, mask, kwargs)`` or ``None``).
        :rtype: tuple or None
        """
        return self._nir_controller.snapshot_nir_pipeline_inputs(
            allow_suppressed=allow_suppressed,
            nir_full_frame=nir_full_frame,
            rgb_full_frame=rgb_full_frame,
        )

    def _on_nir_preview_ready(self, vis: np.ndarray):
        """
        Slot: forward processed-NIR preview to :py:class:`nir_pipeline_controller.NirPipelineController`.

        :param vis: Processed visualization for the processed-NIR label.
        :type vis: numpy.ndarray
        """
        self._nir_controller.on_nir_preview_ready(vis)

    def _on_nir_preview_error(self, msg: str):
        """
        Slot: forward NIR pipeline errors to :py:class:`nir_pipeline_controller.NirPipelineController`.

        :param msg: Error description from :py:class:`camera_app.NirPipelineWorker`.
        :type msg: str
        """
        self._nir_controller.on_nir_preview_error(msg)

    def _on_nir_vein_mask_ready(self, vein_mask: np.ndarray):
        """
        Slot: optionally dump debug images, then forward the vein mask to the projector pipeline.

        :param vein_mask: Vein mask from :py:class:`camera_app.NirPipelineWorker` (float32, pipeline output layout).
        :type vein_mask: numpy.ndarray
        """
        self._debug_save_cycle_vein_mask(vein_mask)
        self._projector_controller.on_nir_mask_ready(vein_mask)

    def _debug_save_cycle_inputs(self, idx: int, rgb_full_frame: np.ndarray, nir_u8: np.ndarray):
        """
        Write RGB and NIR inputs for a projector cycle to ``_debug_cycle_dump_dir`` when enabled.

        :param idx: Cycle index used in filenames.
        :type idx: int
        :param rgb_full_frame: Full RGB frame or empty.
        :type rgb_full_frame: numpy.ndarray
        :param nir_u8: Full NIR frame or empty.
        :type nir_u8: numpy.ndarray
        """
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
        """
        Write the vein mask for the active debug cycle index to disk when dumping is enabled.

        Clears ``_debug_active_idx`` after a write attempt.

        :param vein_mask: Vein mask to save as ``veins_{idx}.png``.
        :type vein_mask: numpy.ndarray
        """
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
        """
        Warp the cropped NIR vein mask into projector pixel space and build an RGB overlay image.

        Combines overlap homographies, optional NIR undistortion, ROI masking, and hand/vein coloring.

        :param vein_mask: Vein mask on the **cropped** NIR image, values in ``[0, 1]``.
        :type vein_mask: numpy.ndarray

        :returns: RGB uint8 ``(H, W, 3)`` projector-sized image, or ``None`` on failure or invalid geometry.
        :rtype: numpy.ndarray or None
        """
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

    def _show_projector_white_roi(self):
        """Show the white ROI phase on the projector (delegates to the projector controller)."""
        self._projector_controller.show_projector_white_roi()

    def _update_nir_raw_preview(self):
        """
        Refresh the raw NIR label using the last frame and Cam2 crop; refits the proc box when initialized.
        """
        if self._last_frame_nir is None:
            return
        c = self._crop2
        crop_tuple = (c["left"], c["right"], c["top"], c["bottom"])
        cropped = self._crop_nir_frame(self._last_frame_nir, crop_tuple)
        if cropped.size == 0:
            return
        if self._initialization_done:
            self._refit_nir_proc_preview_box()
        self._set_label_nir(self.label_nir_raw, cropped)

    def _schedule_processed_nir_preview(self):
        """Request a debounced processed-NIR preview via :class:`~nir_pipeline_controller.NirPipelineController`."""
        self._nir_controller.schedule_processed_nir_preview()

    def _update_nir_label(self):
        """
        Update raw NIR preview; schedule processed preview when not driven solely by the projector cycle.

        When the startup banner is active or projection overlay is off, processed preview is scheduled here.
        """
        self._update_nir_raw_preview()
        # Same gate as NirPipelineController.schedule_processed_nir_preview (inverted).
        if not self.projector_overlay_button.isChecked() or getattr(
            self, "_projector_startup_banner_active", False
        ):
            self._schedule_processed_nir_preview()

    def _refresh_nir_preview(self):
        """Re-run the processed-NIR preview after a parameter change (NIR tuning spins)."""
        self._nir_controller.refresh_nir_preview()

    def _capture_background(self):
        """
        Begin reference (background) capture: white ROI, stop cycle timer, schedule frame collection.

        Waits for frames if streams are not ready yet.
        """
        if self._last_frame_rgb is None and self._last_frame_nir is None:
            if self._initialization_in_progress:
                self.bg_status_label.setText("Warte auf Kamerabilder …")
                self.hint_bar.setVisible(True)
                QtCore.QTimer.singleShot(300, self._capture_background)
            else:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Noch kein Bild",
                    "Die Kameras liefern noch kein Bild. Bitte kurz warten und es erneut versuchen.",
                )
            return
        self._bg_capture_pending = False
        self._bg_capture_rgb_frames = []
        self._bg_capture_nir_frames = []
        self._suppress_projector_until_foreground = True
        self._projector_controller.show_projector_white_roi()
        self._projector_cycle_timer.stop()
        self.bg_status_label.setText("Es wird ein Referenzbild ohne Hand aufgenommen …")
        self.hint_bar.setVisible(True)
        QtCore.QTimer.singleShot(self._bg_capture_delay_ms, self._begin_background_frame_collection)

    def _begin_background_frame_collection(self):
        """
        Arm background capture: show white ROI and collect a short frame stack for averaging.

        Schedules a forced finalize if streams are slow.
        """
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
        """Finalize background capture once enough RGB/NIR frames have been buffered."""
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
        """Force-finalize background capture (fallback when frame targets are not met in time)."""
        if self._bg_capture_pending:
            self._finalize_background_capture()

    def _average_frame_stack(self, frames):
        """
        Average a list of uint8 frames per channel and return a clipped uint8 image.

        :param frames: List of same-shaped frames (may be empty).
        :type frames: list

        :returns: Mean image as uint8, or ``None`` if ``frames`` is empty.
        :rtype: numpy.ndarray or None
        """
        if not frames:
            return None
        stack = np.stack(frames, axis=0).astype(np.float32)
        avg = np.mean(stack, axis=0)
        return np.ascontiguousarray(np.clip(avg, 0, 255).astype(np.uint8))

    def _finalize_background_capture(self):
        """
        Compute averaged RGB/NIR backgrounds, push RGB background to segmentation, refresh UI.

        Ends initialization when applicable and restarts the projector cycle as needed.
        """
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
        self._projector_startup_banner_active = False
        if self._last_frame_nir is not None:
            self._update_nir_raw_preview()
        self._update_main_flow_ui()
        if self._last_frame_nir is not None:
            self._schedule_processed_nir_preview()
        self.initialize_button.setEnabled(True)
        self._projector_controller.ensure_projector_cycle_running()
        if not self.projector_overlay_button.isChecked():
            self._show_projector_white_roi()

    def _refresh_bg_status(self):
        """
        Update the hint bar text for overlap registration and reference capture (when idle).

        Hides the hint bar when RGB/NIR backgrounds exist.
        """
        if self._initialization_in_progress:
            return
        parts = []
        if self._bg_rgb is not None:
            parts.append("RGB")
        if self._bg_nir is not None:
            parts.append("NIR")
        if parts:
            self.bg_status_label.setText("")
            self.hint_bar.setVisible(False)
            return
        if not self._has_overlap_registration():
            self.bg_status_label.setText(
                "Wenn die Projektion nicht zum Arm passt: Kalibrierblatt auf die Fläche legen und "
                "„Projektion ausrichten“ wählen."
            )
            self.hint_bar.setVisible(True)
            return
        if self._bg_rgb is None:
            self.bg_status_label.setText(
                "Zum Start: Bereich freihalten und „Kameras initialisieren“ wählen "
                "(Zähler erscheint auf dem Projektor)."
            )
            self.hint_bar.setVisible(True)
            return
        self.bg_status_label.setText("")
        self.hint_bar.setVisible(False)

    @staticmethod
    def _set_label_rgb(label: QtWidgets.QLabel, rgb: np.ndarray):
        """
        Scale and show a cropped RGB uint8 image on a QLabel.

        :param label: Target label widget.
        :type label: PyQt5.QtWidgets.QLabel
        :param rgb: Non-empty RGB uint8 array ``(H, W, 3)``.
        :type rgb: numpy.ndarray
        """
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
        """
        Apply Cam2 edge crop ``(left, right, top, bottom)`` to a full-sensor NIR frame.

        :param frame: Full-sensor NIR frame.
        :type frame: numpy.ndarray
        :param crop: Pixels to remove from each side ``(left, right, top, bottom)``.
        :type crop: tuple

        :returns: Cropped view or a contiguous copy of ``frame`` if no crop applies.
        :rtype: numpy.ndarray
        """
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
        """
        Scale and show an NIR image on a QLabel (grayscale replicated to RGB when 2-D).

        :param label: Target label widget.
        :type label: PyQt5.QtWidgets.QLabel
        :param frame: Non-empty uint8 image, shape ``(H, W)`` or ``(H, W, C)``.
        :type frame: numpy.ndarray
        """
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
        """
        Start ChArUco overlap calibration: require live stream, ensure projector overlay, run phases.
        """
        if not self._live_on:
            self.show_error(
                "Die Kameras sind noch nicht bereit. Bitte kurz warten, bis die Live-Bilder laufen."
            )
            return
        if not self.projector_overlay_button.isChecked():
            self.projector_overlay_button.setChecked(True)
        QtCore.QTimer.singleShot(400, self._charuco_phase_place_pattern)

    def _charuco_phase_place_pattern(self):
        """Clear projector left margin and schedule the board display phase."""
        w = self._projector_window
        if w is None:
            self.show_error("Die Projektionsanzeige konnte nicht geöffnet werden.")
            return
        w.set_left_margin_px(0)
        QtCore.QTimer.singleShot(250, self._charuco_phase_show_board)

    def _charuco_phase_show_board(self):
        """
        Render the ChArUco board at projector resolution, enter Charuco mode, prompt user, then compute.
        """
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
            "Projektion ausrichten",
            "Dieser Schritt ist nur nötig, wenn die Venen auf dem Arm und die Projektion "
            "aneinander vorbeilaufen.\n\n"
            "Legen Sie das Kalibrierblatt wie vorgegeben auf die Fläche. "
            "Mit OK wird das aktuelle Kamerabild ausgewertet.",
        )
        self._charuco_phase_compute_and_restore()

    def _charuco_phase_compute_and_restore(self):
        """
        Run :py:func:`projector_overlap_calibration.compute_overlap_calibration`, update crops/homographies, persist.

        Restores projector window state and main-flow UI in ``finally``.
        """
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
            detail = (
                "Die Projektion sollte nun besser zum Kamerabild passen.\n\n"
                + (
                    "Die Einstellungen wurden gespeichert."
                    if save_ok
                    else "Die Einstellungen konnten nicht automatisch gespeichert werden."
                )
            )
            QtWidgets.QMessageBox.information(self, "Ausrichtung", detail)
        except Exception as e:
            self.show_error(str(e))
        finally:
            if win is not None:
                win.leave_charuco_mode(0)
            if not self.projector_overlay_button.isChecked():
                self.projector_overlay_button.setChecked(True)
            self._update_main_flow_ui()
            if self._projector_startup_banner_active:
                self._projector_cycle_timer.stop()
                self._refresh_projector_startup_banner()

    def _on_projector_toggled(self, checked: bool):
        """
        Slot: forward projector toggle to the controller and refresh the button label.

        :param checked: Whether vein projection overlay is enabled.
        :type checked: bool
        """
        self._projector_controller.on_projector_toggled(checked)
        self.sync_vein_projection_button_label()

    def _on_projector_window_closed(self):
        """Slot: notify the projector controller that the projector window was closed."""
        self._projector_controller.on_projector_window_closed()

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------
    def show_error(self, msg):
        """
        Show a modal error dialog.

        :param msg: Message text for the user.
        :type msg: str
        """
        QtWidgets.QMessageBox.critical(self, "Fehler", msg)

    # ------------------------------------------------------------------
    # Clean shutdown
    # ------------------------------------------------------------------
    def closeEvent(self, event):
        """
        Ensure proper shutdown of camera threads and the camera manager
        when the application window is closed.

        :param event: Qt close event for this widget.
        :type event: PyQt5.QtGui.QCloseEvent
        """
        try:
            self._app_closing = True
            try:
                self._persist_gui_settings()
            except Exception as e:
                print(f"[APP] save config on quit: {e}")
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
