"""
Projector overlay window and helper frame builders.

Contains a fullscreen QWidget used as projector output and utility functions to
build white-ROI and countdown RGB frames.
"""
from __future__ import annotations

import numpy as np
import cv2 as cv
from PyQt5 import QtWidgets, QtGui, QtCore

# TODO: fix docstrings and delete deprecated functions

# Guard against bogus geometry (multi-monitor / DPI bugs) allocating gigabytes.
_MAX_PROJECTOR_FRAME_DIM = 8192


def clamp_projector_dims(width: int, height: int) -> tuple[int, int]:
    """Clamp width/height to a safe range for RGB frame buffers and QImages."""
    w = max(1, min(int(width), _MAX_PROJECTOR_FRAME_DIM))
    h = max(1, min(int(height), _MAX_PROJECTOR_FRAME_DIM))
    return w, h


def _numpy_to_qimage(frame: np.ndarray) -> QtGui.QImage:
    """
    Convert a NumPy grayscale/RGB frame to a detached ``QImage``.
    """
    a = np.ascontiguousarray(frame)
    h, w = a.shape[:2]
    bpl = w if a.ndim == 2 else w * a.shape[2]
    fmt = QtGui.QImage.Format_Grayscale8 if a.ndim == 2 else QtGui.QImage.Format_RGB888

    # Avoid creating an extra Python bytes object for each frame.
    return QtGui.QImage(a.data, w, h, bpl, fmt).copy()


class ProjectorOverlayWindow(QtWidgets.QWidget):
    """
    Dedicated top-level projector window for mask/countdown display.
    """

    def __init__(self) -> None:
        super().__init__(None)
        self._owner = None
        self.setWindowFlags(QtCore.Qt.Window | QtCore.Qt.WindowCloseButtonHint | QtCore.Qt.WindowMinMaxButtonsHint)
        self.setWindowTitle("Projektor: Hand-Maske")
        self.setStyleSheet("background-color: black;")
        self._label = QtWidgets.QLabel()
        self._label.setAlignment(QtCore.Qt.AlignCenter)
        self._label.setStyleSheet("background-color: black;")
        # Do not use setScaledContents(True): with fullscreen + large QPixmaps it can trigger
        # std::bad_allocation / "init: bad allocation" on some Windows GPU drivers.
        self._label.setScaledContents(False)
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

    def set_left_margin_px(self, px: int) -> None:
        """
        Set left margin for projected content.

        Currently forced to zero; kept for API compatibility.

        :param px: left margin in pixels.
        :type px: int
        """
        _ = px
        self._layout.setContentsMargins(0, 0, 0, 0)

    def set_vein_mask_title(self) -> None:
        """
        Set window title for normal vein-mask operation.
        """
        self.setWindowTitle("Projektor: Venen-Maske (NIR, ChArUco-gemappt)")

    def show_fullscreen_on_screen(self, screen_index: int) -> None:
        """
        Move the window to the selected screen and show fullscreen.

        :param screen_index: Index in ``QGuiApplication.screens()``.
        :type screen_index: int
        """
        screens = QtGui.QGuiApplication.screens()
        if screens:
            idx = min(max(0, int(screen_index)), len(screens) - 1)
            self.setGeometry(screens[idx].geometry())
        self.set_left_margin_px(0)
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def set_image_rgb(self, rgb: np.ndarray) -> None:
        """
        Display an RGB frame unless ChArUco mode is active.

        :param rgb: RGB frame.
        :type rgb: np.ndarray
        """
        if rgb.size == 0 or self._charuco_active:
            return
        h, w = rgb.shape[:2]
        if w > _MAX_PROJECTOR_FRAME_DIM or h > _MAX_PROJECTOR_FRAME_DIM:
            cw, ch = clamp_projector_dims(w, h)
            rgb = cv.resize(rgb, (cw, ch), interpolation=cv.INTER_AREA)
        self._label.setPixmap(QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb)))

    def enter_charuco_mode(self, rgb: np.ndarray) -> None:
        """
        Lock the display into ChArUco mode and show calibration frame.

        :param rgb: RGB frame.
        :type rgb: np.ndarray
        """
        if rgb.size == 0:
            return
        self._charuco_active = True
        self._layout.setContentsMargins(0, 0, 0, 0)
        h, w = rgb.shape[:2]
        if w > _MAX_PROJECTOR_FRAME_DIM or h > _MAX_PROJECTOR_FRAME_DIM:
            cw, ch = clamp_projector_dims(w, h)
            rgb = cv.resize(rgb, (cw, ch), interpolation=cv.INTER_AREA)
        self._label.setPixmap(QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb)))

    def leave_charuco_mode(self, left_margin_px: int) -> None:
        """
        Leave ChArUco mode and clear the current pixmap.
        """
        self._charuco_active = False
        self._label.clear()
        self.set_left_margin_px(left_margin_px)

    def closeEvent(self, event) -> None:
        """
        Notify owner callback before accepting close event.

        :param event: Closing event.
        :type event: QtCore.QEvent
        """
        owner = self._owner
        self._owner = None
        if owner is not None:
            owner._on_projector_window_closed()
        event.accept()


def build_white_roi_frame(width: int, height: int, roi_xywh=None) -> np.ndarray:
    """
    Build black frame with white ROI rectangle; fallback to full white.

    :param width: Output width in pixels.
    :param height: Output height in pixels.
    :param roi_xywh: Optional ``(x, y, w, h)`` ROI tuple/list.
    :returns: RGB ``uint8`` image.
    :rtype: numpy.ndarray
    """
    w, h = clamp_projector_dims(width, height)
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
    """Build a black fullscreen RGB image with a warning line and large second counter.

    :param width: Frame width in pixels.
    :param height: Frame height in pixels.
    :param value: Seconds left (shown as a large digit).
    :param warning_text: Line above the digit (e.g. „Bereich freihalten“).
    :returns: ``uint8`` RGB array ``(H, W, 3)``.
    """
    w, h = clamp_projector_dims(width, height)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    count = str(max(0, int(value)))
    warn_scale = max(1.35, min(w, h) / 500.0)
    warn_thick = max(2, int(round(warn_scale)))
    cv.putText(
        rgb,
        warning_text,
        (max(20, w // 16), max(70, h // 5)),
        cv.FONT_HERSHEY_SIMPLEX,
        warn_scale,
        (255, 255, 255),
        warn_thick,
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


def build_projector_notice_frame(width: int, height: int, message: str) -> np.ndarray:
    """Build a black fullscreen RGB image with centered white text (multi-line, ``\\n`` separated).

    Used when the projector is open but the device is not ready (no registration or no init yet).

    :param width: Frame width in pixels.
    :param height: Frame height in pixels.
    :param message: Text lines separated by newlines; empty lines are skipped.
    :returns: ``uint8`` RGB array ``(H, W, 3)``.
    """
    w, h = clamp_projector_dims(width, height)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    lines = [ln for ln in message.split("\n") if ln.strip()]
    if not lines:
        return rgb

    scale = max(1.2, min(w, h) / 900.0)
    thick = max(2, int(round(scale)))
    gap = int(56 * scale)

    sizes = [cv.getTextSize(line, cv.FONT_HERSHEY_SIMPLEX, scale, thick)[0] for line in lines]
    # Total block height: sum of line heights plus gaps between lines.
    block_h = sum(th for _, th in sizes) + gap * (len(lines) - 1)
    y = max(0, (h - block_h) // 2) + sizes[0][1]

    for line, (tw, th) in zip(lines, sizes):
        x = max(40, (w - tw) // 2)
        cv.putText(rgb, line, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv.LINE_AA)
        y += th + gap
    return rgb
