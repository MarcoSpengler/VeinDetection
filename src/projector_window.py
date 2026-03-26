import numpy as np
import cv2 as cv
from PyQt5 import QtWidgets, QtGui, QtCore


def _numpy_to_qimage(frame: np.ndarray) -> QtGui.QImage:
    a = np.ascontiguousarray(frame)
    h, w = a.shape[:2]
    bpl = w if a.ndim == 2 else w * a.shape[2]
    fmt = QtGui.QImage.Format_Grayscale8 if a.ndim == 2 else QtGui.QImage.Format_RGB888
    return QtGui.QImage(a.data, w, h, bpl, fmt).copy()


class ProjectorOverlayWindow(QtWidgets.QWidget):
    """Separate top-level window for the mask only."""

    def __init__(self):
        super().__init__(None)
        self._owner = None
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
        _ = px
        self._layout.setContentsMargins(0, 0, 0, 0)

    def set_vein_mask_title(self):
        self.setWindowTitle("Projektor: Venen-Maske (NIR, ChArUco-gemappt)")

    def show_fullscreen_on_screen(self, screen_index: int):
        screens = QtGui.QGuiApplication.screens()
        if screens:
            idx = min(max(0, int(screen_index)), len(screens) - 1)
            self.setGeometry(screens[idx].geometry())
        self.set_left_margin_px(0)
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def set_image_rgb(self, rgb: np.ndarray):
        if rgb.size == 0 or self._charuco_active:
            return
        self._label.setPixmap(QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb)))

    def enter_charuco_mode(self, rgb: np.ndarray):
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


def build_white_roi_frame(width: int, height: int, roi_xywh=None) -> np.ndarray:
    h = max(1, int(height))
    w = max(1, int(width))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    roi = roi_xywh
    if isinstance(roi, (list, tuple)) and len(roi) == 4:
        x, y, rw, rh = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        if rw > 0 and rh > 0:
            x0 = max(0, min(w - 1, x))
            y0 = max(0, min(h - 1, y))
            x1 = max(x0 + 1, min(w, x + rw))
            y1 = max(y0 + 1, min(h, y + rh))
            rgb[y0:y1, x0:x1] = 255
            return rgb
    rgb[:, :] = 255
    return rgb


def build_countdown_frame(width: int, height: int, value: int, warning_text: str) -> np.ndarray:
    h = max(1, int(height))
    w = max(1, int(width))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    count = str(max(0, int(value)))
    cv.putText(
        rgb,
        warning_text,
        (max(20, w // 12), max(60, h // 5)),
        cv.FONT_HERSHEY_SIMPLEX,
        max(0.8, min(w, h) / 900.0),
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )
    cv.putText(
        rgb,
        count,
        (w // 2 - 40, h // 2 + 40),
        cv.FONT_HERSHEY_DUPLEX,
        max(2.0, min(w, h) / 220.0),
        (255, 255, 255),
        5,
        cv.LINE_AA,
    )
    return rgb
