"""Hand region segmentation for live preview.

- **Background model (RGB)** — ``|frame − background|`` thresholded (see
  :func:`segment_hand_from_background`); primary path for the visible camera;
  initialize the empty scene from the GUI when the view is clear.
- **Overlay** — :func:`blend_overlay_rgb` tints the preview with the mask.

Outputs are ``uint8`` masks in full sensor space; cropping is applied in the GUI.

Most code paths require OpenCV (:mod:`cv2`); import fails at call time if
OpenCV is missing, except for pure NumPy helpers such as
:py:func:`blend_overlay_rgb` and :py:func:`mask_preview_rgb`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class HandSegmentationResult:
    """Binary mask from a segmentation step.

    :ivar mask: Foreground mask, ``uint8`` with values ``0`` or ``255``.
    :vartype mask: numpy.ndarray
    """

    mask: np.ndarray  # uint8, 0 / 255


@dataclass
class HandSegmentationParams:
    """Tuning knobs for :func:`segment_hand_from_background`.

    :ivar diff_threshold: Threshold on the blurred absolute difference (clamped to ``1…254``).
    :ivar blur_ksize: Gaussian kernel size (odd, at least ``3``).
    :ivar min_area_ratio: Minimum contour area as a fraction of image pixels.
    :ivar max_area_ratio: Maximum contour area as a fraction of image pixels.
    """

    diff_threshold: int = 25
    blur_ksize: int = 5
    min_area_ratio: float = 0.003
    max_area_ratio: float = 0.92


def _require_cv2() -> None:
    """Raise ImportError if OpenCV was not imported."""
    if cv2 is None:
        raise ImportError("hand_segmentation requires OpenCV (pip install opencv-python)")


def _to_gray_u8(frame: np.ndarray) -> np.ndarray:
    """Convert a frame to single-channel ``uint8`` grayscale.

    :param frame: Grayscale, single-channel, or RGB (first three channels used).
    :type frame: numpy.ndarray

    :returns: Contiguous 2D ``uint8`` image.
    :rtype: numpy.ndarray

    :raises ValueError: If ``frame`` has an unsupported shape.
    """
    _require_cv2()
    if frame.ndim == 2:
        return np.ascontiguousarray(frame.astype(np.uint8, copy=False))
    if frame.ndim == 3:
        ch = frame.shape[2]
        if ch == 1:
            return np.ascontiguousarray(frame[:, :, 0].astype(np.uint8, copy=False))
        if ch >= 3:
            return cv2.cvtColor(np.ascontiguousarray(frame[:, :, :3]), cv2.COLOR_RGB2GRAY)
    raise ValueError(f"unsupported frame shape {frame.shape}")


def _largest_plausible_blob(
        binary: np.ndarray,
        min_area_ratio: float,
        max_area_ratio: float,
) -> HandSegmentationResult:
    """Select the largest contour whose area lies in the given fraction of image area.

    :param binary: Binary image (e.g. ``255`` foreground).
    :type binary: numpy.ndarray
    :param min_area_ratio: Minimum contour area as a fraction of ``H * W``.
    :type min_area_ratio: float
    :param max_area_ratio: Maximum contour area as a fraction of ``H * W``.
    :type max_area_ratio: float

    :returns: Filled mask for the best contour, or empty mask.
    :rtype: HandSegmentationResult
    """
    _require_cv2()
    h, w = binary.shape[:2]
    area_img = float(h * w)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    amin = min_area_ratio * area_img
    amax = max_area_ratio * area_img
    best = None
    best_area = 0.0
    for c in contours:
        a = float(cv2.contourArea(c))
        if a < amin or a > amax:
            continue
        if a > best_area:
            best_area = a
            best = c
    mask = np.zeros((h, w), dtype=np.uint8)
    if best is not None:
        cv2.drawContours(mask, [best], -1, 255, thickness=cv2.FILLED)
    return HandSegmentationResult(mask=mask)


def segment_hand_from_background(
        frame: np.ndarray,
        background: np.ndarray,
        params: HandSegmentationParams | None = None,
) -> HandSegmentationResult:
    """Segment foreground vs a stored empty-scene background (RGB path).

    Converts ``frame`` and ``background`` to grayscale, computes absolute
    difference, Gaussian blur, threshold, morphology (open/close), then keeps
    the largest contour whose area lies between ``min_area_ratio`` and
    ``max_area_ratio`` of the image (see :class:`HandSegmentationParams`).

    :param frame: Current frame (grayscale or RGB).
    :type frame: numpy.ndarray
    :param background: Reference background of the same spatial size as ``frame``.
    :type background: numpy.ndarray
    :param params: Segmentation tuning; defaults used when ``None``.
    :type params: HandSegmentationParams, optional

    :returns: Filled binary mask and contour for the selected blob.
    :rtype: HandSegmentationResult

    :raises ValueError: If ``frame`` and ``background`` differ in height/width.
    """
    _require_cv2()
    p = params or HandSegmentationParams()
    if frame.shape[:2] != background.shape[:2]:
        raise ValueError("frame and background must have the same height and width")
    gf = _to_gray_u8(frame)
    gb = _to_gray_u8(background)
    diff = cv2.absdiff(gf, gb)
    k = max(3, p.blur_ksize | 1)
    diff = cv2.GaussianBlur(diff, (k, k), 0)
    _, binary = cv2.threshold(
        diff, int(np.clip(p.diff_threshold, 1, 254)), 255, cv2.THRESH_BINARY
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    return _largest_plausible_blob(closed, p.min_area_ratio, p.max_area_ratio)


def blend_overlay_rgb(
        frame_rgb: np.ndarray,
        mask: np.ndarray,
        color_rgb: Tuple[int, int, int] = (0, 255, 100),
        alpha: float = 0.35,
        mask_offset_x: int = 0,
) -> np.ndarray:
    """Blend a semi-transparent color onto an RGB frame where ``mask`` is foreground.

    :param frame_rgb: RGB image, ``uint8``, shape ``(H, W, 3)``.
    :type frame_rgb: numpy.ndarray
    :param mask: Binary mask ``0`` / ``255``, same ``H`` and ``W`` as ``frame_rgb``.
    :type mask: numpy.ndarray
    :param color_rgb: Overlay RGB tuple ``(R, G, B)``.
    :type color_rgb: tuple[int, int, int], optional
    :param alpha: Blend factor for the overlay color (``0`` = unchanged, ``1`` = solid color).
    :type alpha: float, optional
    :param mask_offset_x: Column shift for sampling the mask: column ``x`` uses ``mask[:, x - mask_offset_x]``.
    :type mask_offset_x: int, optional

    :returns: Blended RGB image, ``uint8``.
    :rtype: numpy.ndarray

    :raises ValueError: If ``frame_rgb`` and ``mask`` differ in height/width.
    """
    if mask.shape[:2] != frame_rgb.shape[:2]:
        raise ValueError("frame and mask must have the same height and width")
    out = frame_rgb.astype(np.float32, copy=False)
    c = np.array(color_rgb, dtype=np.float32)
    ox = int(mask_offset_x)
    if ox == 0:
        m = mask > 0
    else:
        _, w = mask.shape[:2]
        idx = np.arange(w, dtype=np.int32) - ox
        valid = (idx >= 0) & (idx < w)
        safe_idx = np.clip(idx, 0, w - 1)
        m = (mask[:, safe_idx] > 0) & valid[np.newaxis, :]
    out[m] = out[m] * (1.0 - alpha) + c * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_preview_rgb(
        mask: np.ndarray,
        color_rgb: Tuple[int, int, int] = (0, 255, 0),
        color_bg: Tuple[int, int, int] = (255, 255, 255)
) -> np.ndarray:
    """Build an RGB visualization: foreground and background colors (e.g. projector preview).

    :param mask: Binary mask, ``0`` / ``255``.
    :type mask: numpy.ndarray
    :param color_rgb: RGB color where ``mask > 0``.
    :type color_rgb: tuple[int, int, int], optional
    :param color_bg: RGB color where ``mask == 0``.
    :type color_bg: tuple[int, int, int], optional

    :returns: RGB image ``(H, W, 3)``, ``uint8``.
    :rtype: numpy.ndarray
    """
    h, w = mask.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[mask > 0] = color_rgb
    out[mask == 0] = color_bg
    return out
