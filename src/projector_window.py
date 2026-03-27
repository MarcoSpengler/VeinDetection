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

    def resizeEvent(self, event) -> None:  # pylint: disable=invalid-name
        """
        When the owner is in startup-banner mode, rebuild the banner to match the new size.
        """
        super().resizeEvent(event)
        owner = self._owner
        if owner is not None and getattr(owner, "_projector_startup_banner_active", False):
            owner._refresh_projector_startup_banner()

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
        self._label.setScaledContents(True)
        self._label.setPixmap(QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb)))

    def leave_charuco_mode(self, left_margin_px: int) -> None:
        """
        Leave ChArUco mode and clear the current pixmap.
        """
        self._charuco_active = False
        self._label.clear()
        self.set_left_margin_px(left_margin_px)

    def closeEvent(self, event) -> None:  # pylint: disable=invalid-name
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


def _draw_countdown_warning_line(
    rgb: np.ndarray,
    w: int,
    h: int,
    warning_text: str,
) -> None:
    font_warn = cv.FONT_HERSHEY_SIMPLEX
    margin = max(24, min(w, h) // 40)
    max_tw = w - 2 * margin
    thick_w = max(2, min(w, h) // 350)
    scale_warn = min(w, h) / 160.0
    for _ in range(40):
        tw, th = cv.getTextSize(warning_text, font_warn, scale_warn, thick_w)[0]
        if tw <= max_tw:
            break
        scale_warn *= 0.88
    else:
        scale_warn = max(0.6, scale_warn)
    tw, th = cv.getTextSize(warning_text, font_warn, scale_warn, thick_w)[0]
    x_warn = (w - tw) // 2
    y_warn = max(th + margin, h // 4 + th // 2)
    cv.putText(
        rgb,
        warning_text,
        (x_warn, y_warn),
        font_warn,
        scale_warn,
        (255, 255, 255),
        thick_w,
        cv.LINE_AA,
    )


def _draw_countdown_digit(rgb: np.ndarray, w: int, h: int, value: int) -> None:
    count = str(max(0, int(value)))
    font_num = cv.FONT_HERSHEY_DUPLEX
    scale_num = max(2.0, min(w, h) / 220.0)
    thick_n = 5
    (nw, nh), _ = cv.getTextSize(count, font_num, scale_num, thick_n)
    x_num = (w - nw) // 2
    y_num = h // 2 + nh // 2
    cv.putText(
        rgb,
        count,
        (x_num, y_num),
        font_num,
        scale_num,
        (255, 255, 255),
        thick_n,
        cv.LINE_AA,
    )


def build_countdown_frame(width: int, height: int, value: int, warning_text: str) -> np.ndarray:
    """
    Build RGB countdown image with warning text for projector initialization.

    Warning line is scaled to fit the frame, centered horizontally, and placed
    in the upper third. The digit uses the existing large centered style.
    Use ASCII-only text: OpenCV Hershey fonts do not render Unicode (e.g. em dash)
    reliably and may show ``?`` placeholders.
    """
    h = max(1, int(height))
    w = max(1, int(width))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    _draw_countdown_warning_line(rgb, w, h, warning_text)
    _draw_countdown_digit(rgb, w, h, value)
    return rgb


def _banner_best_text_scale(
    text: str,
    font: int,
    *,
    w: int,
    h: int,
    max_tw: int,
    thick: int,
) -> float:
    lo, hi = 0.4, min(w, h) / 28.0
    best = lo
    for _ in range(28):
        mid = (lo + hi) / 2.0
        tw, _ = cv.getTextSize(text, font, mid, thick)[0]
        if tw <= max_tw:
            best = mid
            lo = mid
        else:
            hi = mid
    return best


def _banner_draw_two_lines(  # pylint: disable=too-many-locals
    rgb: np.ndarray,
    *,
    w: int,
    h: int,
    primary: str,
    secondary: str,
    font: int,
    max_tw: int,
) -> None:
    thick_p = max(2, min(w, h) // 400)
    scale_p = _banner_best_text_scale(
        primary, font, w=w, h=h, max_tw=max_tw, thick=thick_p
    )
    (tw, th), bl = cv.getTextSize(primary, font, scale_p, thick_p)
    thick_s = max(1, min(w, h) // 500)
    scale_s = min(
        _banner_best_text_scale(
            secondary, font, w=w, h=h, max_tw=max_tw, thick=thick_s
        ),
        scale_p * 0.55,
    )
    (tw2, th2), bl2 = cv.getTextSize(secondary, font, scale_s, thick_s)
    gap = max(16, h // 28)
    total = th + bl + gap + th2 + bl2
    y_base1 = h // 2 - total // 2 + th
    x0 = (w - tw) // 2
    cv.putText(rgb, primary, (x0, y_base1), font, scale_p, (255, 255, 255), thick_p, cv.LINE_AA)
    x1 = (w - tw2) // 2
    y_base2 = y_base1 + bl + gap + th2
    cv.putText(
        rgb,
        secondary,
        (x1, y_base2),
        font,
        scale_s,
        (220, 220, 220),
        thick_s,
        cv.LINE_AA,
    )


def _banner_draw_single_line(
    rgb: np.ndarray,
    *,
    w: int,
    h: int,
    primary: str,
    font: int,
    max_tw: int,
) -> None:
    thick_p = max(2, min(w, h) // 400)
    scale_p = _banner_best_text_scale(
        primary, font, w=w, h=h, max_tw=max_tw, thick=thick_p
    )
    (tw, th), _ = cv.getTextSize(primary, font, scale_p, thick_p)
    y_base1 = h // 2 + th // 2
    x0 = (w - tw) // 2
    cv.putText(rgb, primary, (x0, y_base1), font, scale_p, (255, 255, 255), thick_p, cv.LINE_AA)


def build_projector_banner_frame(
    width: int,
    height: int,
    primary: str,
    secondary: str | None = None,
) -> np.ndarray:
    """
    Full-window black frame with large centered white text for startup / operator prompts.
    """
    h = max(1, int(height))
    w = max(1, int(width))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    font = cv.FONT_HERSHEY_SIMPLEX
    margin = max(24, min(w, h) // 40)
    max_tw = w - 2 * margin
    if secondary:
        _banner_draw_two_lines(
            rgb, w=w, h=h, primary=primary, secondary=secondary, font=font, max_tw=max_tw
        )
    else:
        _banner_draw_single_line(rgb, w=w, h=h, primary=primary, font=font, max_tw=max_tw)
    return rgb
