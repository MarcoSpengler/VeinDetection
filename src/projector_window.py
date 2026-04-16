"""
Projector overlay window and helper frame builders.

Provides :class:`ProjectorOverlayWindow`, a fullscreen widget for mask / ChArUco /
banner output, and pure NumPy helpers that render RGB ``uint8`` frames for the
projector (:py:func:`build_white_roi_frame`, :py:func:`build_countdown_frame`,
:py:func:`build_projector_banner_frame`).

:py:func:`_numpy_to_qimage` is shared with the main GUI for pixmap conversion.
"""
from __future__ import annotations

import numpy as np
import cv2 as cv
from PyQt5 import QtWidgets, QtGui, QtCore


def _numpy_to_qimage(frame: np.ndarray) -> QtGui.QImage:
    """
    Convert a NumPy image to a **copied** :class:`PyQt5.QtGui.QImage` (safe lifetime).

    :param frame: Grayscale ``(H, W)`` ``uint8`` or RGB ``(H, W, 3)`` ``uint8``.
    :type frame: numpy.ndarray

    :returns: Detached ``QImage`` in ``Format_Grayscale8`` or ``Format_RGB888``.
    :rtype: PyQt5.QtGui.QImage
    """
    a = np.ascontiguousarray(frame)
    h, w = a.shape[:2]
    bpl = w if a.ndim == 2 else w * a.shape[2]
    fmt = QtGui.QImage.Format_Grayscale8 if a.ndim == 2 else QtGui.QImage.Format_RGB888

    # Avoid creating an extra Python bytes object for each frame.
    return QtGui.QImage(a.data, w, h, bpl, fmt).copy()


class ProjectorOverlayWindow(QtWidgets.QWidget):
    """
    Top-level fullscreen window showing projector output (hand mask, vein mask, ChArUco, banners).

    :py:class:`projector_controller.ProjectorController` sets ``_owner`` to the main
    :py:class:`camera_app.CameraApp` so :py:meth:`resizeEvent` can refresh the startup
    banner and :py:meth:`closeEvent` can notify the app when the window closes.

    .. note::

        :py:meth:`set_left_margin_px` is a compatibility stub: margins are always zero;
        call sites may still pass a margin for historical API reasons.
    """

    def __init__(self) -> None:
        """
        Build an undecorated black window with a centered, scaled ``QLabel`` pixmap.
        """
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

    def resizeEvent(self, event) -> None:
        """
        If the owner app is showing the projector startup banner, rebuild it for the new size.

        :param event: Qt resize event.
        :type event: PyQt5.QtGui.QResizeEvent
        """
        super().resizeEvent(event)
        owner = self._owner
        if owner is not None and getattr(owner, "_projector_startup_banner_active", False):
            owner._refresh_projector_startup_banner()

    def set_left_margin_px(self, px: int) -> None:
        """
        Compatibility hook for a former left-margin layout; **always applies zero margins**.

        Callers (e.g. :py:meth:`leave_charuco_mode`) may still pass ``px``; it is ignored.

        :param px: Ignored; reserved for API compatibility.
        :type px: int
        """
        _ = px
        self._layout.setContentsMargins(0, 0, 0, 0)

    def set_vein_mask_title(self) -> None:
        """
        Set the window title for live NIR vein-mask projection (post-calibration).
        """
        self.setWindowTitle("Projektor: Venen-Maske (NIR, ChArUco-gemappt)")

    def show_fullscreen_on_screen(self, screen_index: int) -> None:
        """
        Move the window to ``screen_index``, apply zero margins, and show fullscreen.

        :param screen_index: Index into :meth:`PyQt5.QtGui.QGuiApplication.screens` (clamped).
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
        Show a live RGB frame on the label (hand mask, vein mask, etc.).

        No-op if ``rgb`` is empty or :py:meth:`enter_charuco_mode` has locked ChArUco display.

        :param rgb: RGB image ``uint8``, shape ``(H, W, 3)``.
        :type rgb: numpy.ndarray
        """
        if rgb.size == 0 or self._charuco_active:
            return
        self._label.setPixmap(QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb)))

    def enter_charuco_mode(self, rgb: np.ndarray) -> None:
        """
        Lock the projector into ChArUco calibration display; further :py:meth:`set_image_rgb` calls are ignored.

        :param rgb: Full-screen ChArUco pattern, RGB ``uint8``.
        :type rgb: numpy.ndarray
        """
        if rgb.size == 0:
            return
        self._charuco_active = True
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._label.setScaledContents(True)
        self._label.setPixmap(QtGui.QPixmap.fromImage(_numpy_to_qimage(rgb)))

    def leave_charuco_mode(self, left_margin_px: int) -> None:
        """
        Exit ChArUco mode, clear the pixmap, and reapply margins via :py:meth:`set_left_margin_px`.

        :param left_margin_px: Passed to :py:meth:`set_left_margin_px` (currently no visual effect).
        :type left_margin_px: int
        """
        self._charuco_active = False
        self._label.clear()
        self.set_left_margin_px(left_margin_px)

    def closeEvent(self, event) -> None:
        """
        Clear ``_owner`` and notify the owning :py:class:`camera_app.CameraApp` that the window closed.

        :param event: Window close event.
        :type event: PyQt5.QtGui.QCloseEvent
        """
        owner = self._owner
        self._owner = None
        if owner is not None:
            owner._on_projector_window_closed()
        event.accept()


def build_white_roi_frame(width: int, height: int, roi_xywh=None) -> np.ndarray:
    """
    Build a black RGB frame with a white axis-aligned rectangle (projector alignment aid).

    If ``roi_xywh`` is missing or invalid, returns a **solid white** full frame.

    :param width: Output width in pixels (at least ``1``).
    :type width: int

    :param height: Output height in pixels (at least ``1``).
    :type height: int

    :param roi_xywh: Optional ROI ``(x, y, width, height)`` in projector pixels, or ``None``.
    :type roi_xywh: tuple[int, int, int, int] | list[int] | None

    :returns: RGB ``uint8`` array, shape ``(height, width, 3)``.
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


def build_countdown_frame(width: int, height: int, value: int, warning_text: str) -> np.ndarray:
    """
    Build a black RGB frame with a warning line and a large centered countdown digit.

    Used during boot initialization (:py:mod:`initialization_controller`). The warning line
    is scaled to fit the width, centered, and placed in the upper third; the digit is centered
    vertically in the lower portion.

    :param width: Frame width in pixels (at least ``1``).
    :type width: int

    :param height: Frame height in pixels (at least ``1``).
    :type height: int

    :param value: Non-negative integer shown as the countdown digit (``str`` conversion).
    :type value: int

    :param warning_text: Single-line warning string (ASCII recommended).
    :type warning_text: str

    :returns: RGB ``uint8`` array, shape ``(height, width, 3)``.
    :rtype: numpy.ndarray
    """
    h = max(1, int(height))
    w = max(1, int(width))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    count = str(max(0, int(value)))
    font_warn = cv.FONT_HERSHEY_SIMPLEX
    font_num = cv.FONT_HERSHEY_DUPLEX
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
    # Baseline so the line sits in the upper third, horizontally centered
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
    return rgb


def build_projector_banner_frame(
    width: int,
    height: int,
    primary: str,
    secondary: str | None = None,
) -> np.ndarray:
    """
    Full-window black RGB frame with centered OpenCV text (startup / operator messages).

    ``primary`` is drawn large; ``secondary``, if given, is smaller and placed below.
    Font scales are chosen so lines fit the frame width.

    :param width: Frame width in pixels (at least ``1``).
    :type width: int

    :param height: Frame height in pixels (at least ``1``).
    :type height: int

    :param primary: Main message (ASCII recommended for Hershey fonts).
    :type primary: str

    :param secondary: Optional second line; ``None`` for a single-line banner.
    :type secondary: str or None

    :returns: RGB ``uint8`` array, shape ``(height, width, 3)``.
    :rtype: numpy.ndarray
    """
    h = max(1, int(height))
    w = max(1, int(width))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    font = cv.FONT_HERSHEY_SIMPLEX
    margin = max(24, min(w, h) // 40)
    max_tw = w - 2 * margin

    def best_scale(text: str, thick: int) -> float:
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

    thick_p = max(2, min(w, h) // 400)
    scale_p = best_scale(primary, thick_p)
    (tw, th), bl = cv.getTextSize(primary, font, scale_p, thick_p)

    if secondary:
        thick_s = max(1, min(w, h) // 500)
        scale_s = min(best_scale(secondary, thick_s), scale_p * 0.55)
        (tw2, th2), bl2 = cv.getTextSize(secondary, font, scale_s, thick_s)
        gap = max(16, h // 28)
        total = th + bl + gap + th2 + bl2
        y_base1 = h // 2 - total // 2 + th
    else:
        tw2 = th2 = bl2 = 0
        y_base1 = h // 2 + th // 2

    x0 = (w - tw) // 2
    cv.putText(rgb, primary, (x0, y_base1), font, scale_p, (255, 255, 255), thick_p, cv.LINE_AA)
    if secondary:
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
    return rgb
