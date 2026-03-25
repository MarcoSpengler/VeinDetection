import copy
import os
import numpy as np

# PyQt modules for GUI, images and Qt core functionality
from PyQt5 import QtWidgets, QtGui, QtCore

# Custom camera worker handling acquisition in a separate thread
from camera_calibration import CropRect, apply_crop
from camera_worker import CameraWorker
from projector_overlap_calibration import (
    compute_overlap_calibration,
    homography_to_list,
    build_charuco_board_image,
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
    error_occurred = QtCore.pyqtSignal(str)

    @QtCore.pyqtSlot(np.ndarray, np.ndarray, object)
    def run(self, nir_u8: np.ndarray, mask: np.ndarray, kwargs: dict):
        try:
            vein_mask = process_images(nir_u8, mask, **kwargs)
            vis = _nir_preview_with_mask_overlay(nir_u8, vein_mask)
            self.preview_ready.emit(np.ascontiguousarray(vis))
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
        """Empty black strip on the left so the mask can line up with physical projection."""
        px = max(0, int(px))
        self._layout.setContentsMargins(px, 0, 0, 0)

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
        self._charuco_saved_margin = 0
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
            "Zweites Fenster nur mit RGB-Hand-Maske (grün auf grau), "
            "z. B. für Beamer-Anpassung."
        )

        self.projector_left_margin_slider = QtWidgets.QSpinBox()
        self.projector_left_margin_slider.setRange(0, 500)
        self.projector_left_margin_slider.setValue(
            int(self._gui_cfg["projector_left_margin_px"])
        )
       
        self.projector_left_margin_slider.setToolTip(
            "Linker Rand auf dem Projektor (Pixel), zur Ausrichtung mit den Kamera-Crops."
        )
        self.projector_left_margin_value_label = QtWidgets.QLabel()
        self._update_projector_margin_value_label()

        self.charuco_overlap_button = QtWidgets.QPushButton("ChArUco-Überlappung")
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
        self.nir_gauss_std_x_spin = QtWidgets.QDoubleSpinBox()
        self.nir_gauss_std_x_spin.setRange(0.1, 50.0)
        self.nir_gauss_std_x_spin.setDecimals(2)
        self.nir_gauss_std_x_spin.setSingleStep(0.5)
        self.nir_gauss_std_x_spin.setValue(float(g["nir_gauss_std_x"]))
        self.nir_gauss_std_y_spin = QtWidgets.QDoubleSpinBox()
        self.nir_gauss_std_y_spin.setRange(0.1, 50.0)
        self.nir_gauss_std_y_spin.setDecimals(2)
        self.nir_gauss_std_y_spin.setSingleStep(0.5)
        self.nir_gauss_std_y_spin.setValue(float(g["nir_gauss_std_y"]))
        self.nir_morph_close_spin = QtWidgets.QSpinBox()
        self.nir_morph_close_spin.setRange(1, 31)
        self.nir_morph_close_spin.setSingleStep(2)
        self.nir_morph_close_spin.setValue(int(g["nir_morph_close"]))
        self.nir_morph_close_spin.setToolTip("Morphologisches Closing (Kernel-Kante, ungerade).")
        self.nir_median_kernel_spin = QtWidgets.QSpinBox()
        self.nir_median_kernel_spin.setRange(1, 31)
        self.nir_median_kernel_spin.setSingleStep(2)
        self.nir_median_kernel_spin.setValue(int(g["nir_median_kernel"]))
        self.nir_median_kernel_spin.setToolTip("Median-Filter-Kernel (Vorverarbeitung; optional).")
        self.nir_bilateral_d_spin = QtWidgets.QSpinBox()
        self.nir_bilateral_d_spin.setRange(1, 25)
        self.nir_bilateral_d_spin.setValue(int(g["nir_bilateral_d"]))
        self.nir_bilateral_sigma_color_spin = QtWidgets.QSpinBox()
        self.nir_bilateral_sigma_color_spin.setRange(1, 200)
        self.nir_bilateral_sigma_color_spin.setValue(int(g["nir_bilateral_sigma_color"]))
        self.nir_bilateral_sigma_space_spin = QtWidgets.QSpinBox()
        self.nir_bilateral_sigma_space_spin.setRange(1, 200)
        self.nir_bilateral_sigma_space_spin.setValue(int(g["nir_bilateral_sigma_space"]))

        self.nir_frangi_min_spin = QtWidgets.QSpinBox()
        self.nir_frangi_min_spin.setRange(1, 20)
        self.nir_frangi_min_spin.setValue(int(g["nir_frangi_sigma_min"]))
        self.nir_frangi_max_spin = QtWidgets.QSpinBox()
        self.nir_frangi_max_spin.setRange(1, 20)
        self.nir_frangi_max_spin.setValue(int(g["nir_frangi_sigma_max"]))
        self.nir_frangi_min_spin.setToolTip("Frangi: minimale σ-Skala (Sigma-Liste min…max).")
        self.nir_frangi_max_spin.setToolTip("Frangi: maximale σ-Skala.")

        self.nir_meijering_1_spin = QtWidgets.QSpinBox()
        self.nir_meijering_1_spin.setRange(1, 15)
        self.nir_meijering_1_spin.setValue(int(g["nir_meijering_sigma_1"]))
        self.nir_meijering_2_spin = QtWidgets.QSpinBox()
        self.nir_meijering_2_spin.setRange(1, 15)
        self.nir_meijering_2_spin.setValue(int(g["nir_meijering_sigma_2"]))

        self.nir_sato_1_spin = QtWidgets.QSpinBox()
        self.nir_sato_1_spin.setRange(1, 15)
        self.nir_sato_1_spin.setValue(int(g["nir_sato_sigma_1"]))
        self.nir_sato_2_spin = QtWidgets.QSpinBox()
        self.nir_sato_2_spin.setRange(1, 15)
        self.nir_sato_2_spin.setValue(int(g["nir_sato_sigma_2"]))

        self.nir_scale_step_spin = QtWidgets.QDoubleSpinBox()
        self.nir_scale_step_spin.setRange(0.1, 10.0)
        self.nir_scale_step_spin.setDecimals(3)
        self.nir_scale_step_spin.setSingleStep(0.1)
        self.nir_scale_step_spin.setValue(float(g["nir_scale_step"]))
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

        self.nir_mask_combo = QtWidgets.QComboBox()
        # Indices 0…4 match process_images(mask_type=…)
        self.nir_mask_combo.addItem("Frangi (0)")
        self.nir_mask_combo.addItem("Meijering (1)")
        self.nir_mask_combo.addItem("Sato (2)")
        self.nir_mask_combo.addItem("Frangi × Meijering × Sato (3)")
        self.nir_mask_combo.addItem("Meijering × Sato (4)")
        _mt = int(g.get("nir_mask_type", 0))
        self.nir_mask_combo.setCurrentIndex(max(0, min(4, _mt)))
        self.nir_mask_combo.setToolTip(
            "mask_type für die Pipeline: 0 Frangi, 1 Meijering, 2 Sato, 3 F×M×S, 4 M×S."
        )

        self._nir_pipeline_refresh_widgets = [
            self.nir_clip_spin,
            self.nir_grid_spin,
            self.nir_gauss_spin,
            self.nir_gauss_std_x_spin,
            self.nir_gauss_std_y_spin,
            self.nir_morph_close_spin,
            self.nir_median_kernel_spin,
            self.nir_bilateral_d_spin,
            self.nir_bilateral_sigma_color_spin,
            self.nir_bilateral_sigma_space_spin,
            self.nir_frangi_min_spin,
            self.nir_frangi_max_spin,
            self.nir_meijering_1_spin,
            self.nir_meijering_2_spin,
            self.nir_sato_1_spin,
            self.nir_sato_2_spin,
            self.nir_scale_step_spin,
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
        self.nir_mask_combo.currentIndexChanged.connect(self._refresh_nir_preview)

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
        self.projector_left_margin_slider.valueChanged.connect(self._on_projector_left_margin_changed)
        self.charuco_overlap_button.clicked.connect(self._on_charuco_overlap_clicked)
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
        projector_align_layout.addWidget(QtWidgets.QLabel("Projektor Rand links:"))
        projector_align_layout.addWidget(self.projector_left_margin_slider)
        projector_align_layout.addWidget(self.projector_left_margin_value_label)
        projector_align_layout.addWidget(self.charuco_overlap_button)
        projector_align_layout.addStretch(1)

        nir_mask_row = QtWidgets.QHBoxLayout()
        nir_mask_row.addWidget(QtWidgets.QLabel("NIR-Vorschau: Maske"))
        nir_mask_row.addWidget(self.nir_mask_combo)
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
        _nir_add("Gauss-Kernel", self.nir_gauss_spin)
        _nir_add("Gauss σX / σY", _nir_pair(self.nir_gauss_std_x_spin, self.nir_gauss_std_y_spin))
        _nir_add("Morph Close k", self.nir_morph_close_spin)
        _nir_add("Median k", self.nir_median_kernel_spin)
        _nir_add("Bilateral d", self.nir_bilateral_d_spin)
        _nir_add(
            "Bilateral σ",
            _nir_pair(self.nir_bilateral_sigma_color_spin, self.nir_bilateral_sigma_space_spin),
        )
        _nir_add("Frangi σ", _nir_pair(self.nir_frangi_min_spin, self.nir_frangi_max_spin))
        _nir_add("Meijering σ", _nir_pair(self.nir_meijering_1_spin, self.nir_meijering_2_spin))
        _nir_add("Sato σ", _nir_pair(self.nir_sato_1_spin, self.nir_sato_2_spin))
        _nir_add("Scale step", self.nir_scale_step_spin)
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
            "projector_left_margin_px": int(self.projector_left_margin_slider.value()),
            "projector_screen_index": int(self._projector_screen_index),
            "nir_clip_limit": int(self.nir_clip_spin.value()),
            "nir_grid": int(self.nir_grid_spin.value()),
            "nir_gauss": int(self.nir_gauss_spin.value()),
            "nir_frangi_sigma_min": int(self.nir_frangi_min_spin.value()),
            "nir_frangi_sigma_max": int(self.nir_frangi_max_spin.value()),
            "nir_meijering_sigma_1": int(self.nir_meijering_1_spin.value()),
            "nir_meijering_sigma_2": int(self.nir_meijering_2_spin.value()),
            "nir_sato_sigma_1": int(self.nir_sato_1_spin.value()),
            "nir_sato_sigma_2": int(self.nir_sato_2_spin.value()),
            "nir_scale_step": float(self.nir_scale_step_spin.value()),
            "nir_filter_alpha": float(self.nir_filter_alpha_spin.value()),
            "nir_filter_beta": float(self.nir_filter_beta_spin.value()),
            "nir_filter_gamma": float(self.nir_filter_gamma_spin.value()),
            "nir_vein_threshold": float(self.nir_vein_threshold_spin.value()),
            "nir_hair_threshold": float(self.nir_hair_threshold_spin.value()),
            "nir_vein_bin_close": int(self.nir_vein_bin_close_spin.value()),
            "nir_vein_min_area": int(self.nir_vein_min_area_spin.value()),
            "nir_gauss_std_x": float(self.nir_gauss_std_x_spin.value()),
            "nir_gauss_std_y": float(self.nir_gauss_std_y_spin.value()),
            "nir_bilateral_d": int(self.nir_bilateral_d_spin.value()),
            "nir_bilateral_sigma_color": int(self.nir_bilateral_sigma_color_spin.value()),
            "nir_bilateral_sigma_space": int(self.nir_bilateral_sigma_space_spin.value()),
            "nir_median_kernel": int(self.nir_median_kernel_spin.value()),
            "nir_morph_close": int(self.nir_morph_close_spin.value()),
            "nir_mask_type": int(self.nir_mask_combo.currentIndex()),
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
            "projector": self.projector_overlay_button.isChecked(),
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
        self._seg_worker.publish_rgb(frame, self._segmentation_meta_rgb())
        if self._last_frame_nir is not None:
            self._update_nir_label()

    def update_image2(self, frame: np.ndarray):
        """Update GUI image for camera 2 (NIR); raw crop updates live; mask preview is Einzelbild-only."""
        self._last_frame_nir = np.ascontiguousarray(frame)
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

    def _frangi_sigmas_list(self):
        lo = int(self.nir_frangi_min_spin.value())
        hi = int(self.nir_frangi_max_spin.value())
        if lo > hi:
            lo, hi = hi, lo
        return [float(x) for x in range(lo, hi + 1)]

    def _nir_pipeline_kwargs(self) -> dict:
        return {
            "frangi_sigmas": self._frangi_sigmas_list(),
            "meijering_sigmas": (
                int(self.nir_meijering_1_spin.value()),
                int(self.nir_meijering_2_spin.value()),
            ),
            "sato_sigmas": (
                int(self.nir_sato_1_spin.value()),
                int(self.nir_sato_2_spin.value()),
            ),
            "scale_step": float(self.nir_scale_step_spin.value()),
            "alpha": float(self.nir_filter_alpha_spin.value()),
            "beta": float(self.nir_filter_beta_spin.value()),
            "gamma": float(self.nir_filter_gamma_spin.value()),
            "vein_threshold": float(self.nir_vein_threshold_spin.value()),
            "hair_threshold": float(self.nir_hair_threshold_spin.value()),
            "clip_limit": int(self.nir_clip_spin.value()),
            "grid_size": int(self.nir_grid_spin.value()),
            "gauss_kernel_size": int(self.nir_gauss_spin.value()),
            "gauss_std_x": float(self.nir_gauss_std_x_spin.value()),
            "gauss_std_y": float(self.nir_gauss_std_y_spin.value()),
            "bilateral_d": int(self.nir_bilateral_d_spin.value()),
            "bilateral_sigma_color": int(self.nir_bilateral_sigma_color_spin.value()),
            "bilateral_sigma_space": int(self.nir_bilateral_sigma_space_spin.value()),
            "median_kernel_size": int(self.nir_median_kernel_spin.value()),
            "morph_close_kernel_size": int(self.nir_morph_close_spin.value()),
            "mask_type": int(self.nir_mask_combo.currentIndex()),
            "vein_bin_close_size": int(self.nir_vein_bin_close_spin.value()),
            "vein_min_component_area": int(self.nir_vein_min_area_spin.value()),
        }

    def _snapshot_nir_pipeline_inputs(self):
        """Return (nir_u8, hand_mask, kwargs) or None. Uses only frozen test frames (GUI thread)."""
        if self._test_nir_full is None:
            return None
        c = self._crop2
        crop_tuple = (c["left"], c["right"], c["top"], c["bottom"])
        cropped = self._crop_nir_frame(self._test_nir_full, crop_tuple)
        if cropped.size == 0:
            return None
        try:
            mask = self._rgb_hand_mask_for_nir_preprocess(
                cropped.shape[:2],
                rgb_frame=self._test_rgb_full,
                freeze_rgb=True,
            )
        except Exception as e:
            print(f"[NIR] hand mask: {e}")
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
        if self._test_nir_full is None:
            return
        self._set_label_nir(self.label_nir_proc, vis)
        if self._nir_rerun_pending:
            self._nir_rerun_pending = False
            self._emit_nir_pipeline_job()

    def _on_nir_preview_error(self, msg: str):
        print(f"[NIR pipeline] {msg}")
        self._nir_pipeline_busy = False
        if self._nir_rerun_pending:
            self._nir_rerun_pending = False
            self._emit_nir_pipeline_job()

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
        """Re-run pipeline on frozen test frame (debounced) when parameters change."""
        if self._test_nir_full is None:
            return
        self._nir_preview_timer.stop()
        self._nir_preview_timer.start(220)

    def _update_nir_label(self):
        """Live: only update raw NIR crop; processed mask is single-shot via button."""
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
        self._test_nir_full = np.ascontiguousarray(self._last_frame_nir).copy()
        self._test_rgb_full = (
            np.ascontiguousarray(self._last_frame_rgb).copy()
            if self._last_frame_rgb is not None
            else None
        )
        self._nir_preview_timer.stop()
        self._emit_nir_pipeline_job()

    def _on_nir_test_clear(self):
        self._test_nir_full = None
        self._test_rgb_full = None
        self._nir_rerun_pending = False
        self._nir_pipeline_busy = False
        self.label_nir_proc.clear()
        self.label_nir_proc.setText("Kein Einzelbild")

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
        if self._last_frame_rgb is not None:
            self._bg_rgb = np.ascontiguousarray(self._last_frame_rgb).copy()
            self._seg_worker.set_background(self._bg_rgb)
        if self._last_frame_nir is not None:
            self._bg_nir = np.ascontiguousarray(self._last_frame_nir).copy()
        self._refresh_bg_status()
        if self._last_frame_nir is not None:
            self._update_nir_raw_preview()
            self._schedule_processed_nir_preview()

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
        w.setWindowTitle("Projektor: Hand-Maske (RGB)")

    def _update_projector_margin_value_label(self):
        v = self.projector_left_margin_slider.value()
        self.projector_left_margin_value_label.setText(f"{v} px")

    def _apply_projector_left_margin(self):
        if self._projector_window is None:
            return
        self._projector_window.set_left_margin_px(self.projector_left_margin_slider.value())

    def _on_charuco_overlap_clicked(self):
        if not self._live_on:
            self.show_error("Zuerst „Start Live“ — beide Kameras brauchen aktuelle Bilder.")
            return
        self._charuco_saved_margin = int(self.projector_left_margin_slider.value())
        self._charuco_restore_projector_checked = self.projector_overlay_button.isChecked()
        if not self._charuco_restore_projector_checked:
            self.projector_overlay_button.setChecked(True)
        QtCore.QTimer.singleShot(400, self._charuco_phase_place_pattern)

    def _charuco_phase_place_pattern(self):
        w = self._projector_window
        if w is None:
            self.show_error("Projektor-Fenster konnte nicht geöffnet werden.")
            return
        self.projector_left_margin_slider.blockSignals(True)
        self.projector_left_margin_slider.setValue(0)
        self.projector_left_margin_slider.blockSignals(False)
        self._update_projector_margin_value_label()
        self._apply_projector_left_margin()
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
                win.leave_charuco_mode(self._charuco_saved_margin)
            self.projector_left_margin_slider.blockSignals(True)
            self.projector_left_margin_slider.setValue(self._charuco_saved_margin)
            self.projector_left_margin_slider.blockSignals(False)
            self._update_projector_margin_value_label()
            self._apply_projector_left_margin()
            if not self._charuco_restore_projector_checked:
                self.projector_overlay_button.setChecked(False)

    def _on_projector_left_margin_changed(self, _value: int):
        self._update_projector_margin_value_label()
        self._apply_projector_left_margin()

    def _show_projector_fullscreen_on_configured_screen(self):
        """Place the projector window on the chosen monitor and make it fullscreen."""
        w = self._projector_window
        if w is None:
            return
        screens = QtGui.QGuiApplication.screens()
        if screens:
            idx = min(max(0, self._projector_screen_index), len(screens) - 1)
            w.setGeometry(screens[idx].geometry())
        self._apply_projector_left_margin()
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
        else:
            if self._projector_window is not None:
                self._projector_window.hide()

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