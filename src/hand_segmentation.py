"""Hand region segmentation for live preview.

- **Background model (RGB)** — ``|frame − background|`` thresholded (see
  :func:`segment_hand_from_background`); primary path for the visible camera;
  initialize the empty scene from the GUI when the view is clear.
- **NIR** — Canny edges, morphology to bridge gaps, fill the largest plausible
  contour, then flood-fill interior holes (:func:`segment_hand_nir`); no
  background model.
- **Overlay** — :func:`blend_overlay_rgb` and :func:`blend_rgb_mask_on_nir` tint
  the preview with the mask.

Outputs are ``uint8`` masks in full sensor space; cropping is applied in the GUI.

Most code paths require OpenCV (:mod:`cv2`); import fails at call time if
OpenCV is missing, except for pure NumPy helpers such as
:py:func:`blend_overlay_rgb` and :py:func:`mask_preview_rgb`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class HandSegmentationResult:
    """Binary mask and optional contour from a segmentation step.

    :ivar mask: Foreground mask, ``uint8`` with values ``0`` or ``255``.
    :vartype mask: numpy.ndarray
    :ivar contour: Largest selected contour in OpenCV format, if any.
    :vartype contour: numpy.ndarray or None
    """

    mask: np.ndarray  # uint8, 0 / 255
    contour: Optional[np.ndarray] = None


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

    :returns: Filled mask for the best contour and the contour array, or empty mask.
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
    return HandSegmentationResult(mask=mask, contour=best)


def segment_hand_from_background(
        frame: np.ndarray,
        background: np.ndarray,
        diff_threshold: int = 25,
        blur_ksize: int = 5,
        min_area_ratio: float = 0.003,
        max_area_ratio: float = 0.92,
) -> HandSegmentationResult:
    """Segment foreground vs a stored empty-scene background (RGB path).

    Converts ``frame`` and ``background`` to grayscale, computes absolute
    difference, Gaussian blur, threshold, morphology (open/close), then keeps
    the largest contour whose area lies between ``min_area_ratio`` and
    ``max_area_ratio`` of the image.

    :param frame: Current frame (grayscale or RGB).
    :type frame: numpy.ndarray
    :param background: Reference background of the same spatial size as ``frame``.
    :type background: numpy.ndarray
    :param diff_threshold: Threshold on the blurred absolute difference (clamped to ``1…254``).
    :type diff_threshold: int, optional
    :param blur_ksize: Gaussian kernel size (odd, at least ``3``).
    :type blur_ksize: int, optional
    :param min_area_ratio: Minimum contour area as a fraction of image pixels.
    :type min_area_ratio: float, optional
    :param max_area_ratio: Maximum contour area as a fraction of image pixels.
    :type max_area_ratio: float, optional

    :returns: Filled binary mask and contour for the selected blob.
    :rtype: HandSegmentationResult

    :raises ValueError: If ``frame`` and ``background`` differ in height/width.
    """
    _require_cv2()
    if frame.shape[:2] != background.shape[:2]:
        raise ValueError("frame and background must have the same height and width")
    gf = _to_gray_u8(frame)
    gb = _to_gray_u8(background)
    diff = cv2.absdiff(gf, gb)
    k = max(3, blur_ksize | 1)
    diff = cv2.GaussianBlur(diff, (k, k), 0)
    _, binary = cv2.threshold(
        diff, int(np.clip(diff_threshold, 1, 254)), 255, cv2.THRESH_BINARY
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    return _largest_plausible_blob(closed, min_area_ratio, max_area_ratio)


def _fill_holes_u8(fg: np.ndarray) -> np.ndarray:
    """Fill enclosed holes in a binary foreground mask (``uint8`` ``0`` / ``255``).

    Background is ``0``; foreground ``255``. Flood-fills from the image border on
    the inverted mask, then ORs with ``fg`` so interior holes become foreground.
    If the region touches the border, holes that touch the border are not filled.

    :param fg: Binary foreground mask.
    :type fg: numpy.ndarray

    :returns: Mask with interior holes filled where possible.
    :rtype: numpy.ndarray
    """
    _require_cv2()
    if fg.size == 0:
        return fg
    h, w = fg.shape[:2]
    work = fg.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(work, flood_mask, (0, 0), 255)
    inv = cv2.bitwise_not(work)
    return cv2.bitwise_or(fg, inv)


def _segment_hand_nir_otsu_fallback(
        blur: np.ndarray,
        min_area_ratio: float,
        max_area_ratio: float,
) -> HandSegmentationResult:
    """Fallback when Canny-based NIR segmentation finds no valid contour.

    Runs Otsu (normal and inverted), morphology, picks the largest qualifying blob.

    :param blur: Blurred grayscale ``uint8`` image.
    :type blur: numpy.ndarray
    :param min_area_ratio: Minimum contour area as a fraction of image area.
    :type min_area_ratio: float
    :param max_area_ratio: Maximum contour area as a fraction of image area.
    :type max_area_ratio: float

    :returns: Mask and contour from the best candidate, or an empty mask.
    :rtype: HandSegmentationResult
    """
    _require_cv2()
    h, w = blur.shape
    area_img = float(h * w)

    def largest_mask(binary: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_area = 0
        amin = min_area_ratio * area_img
        amax = max_area_ratio * area_img
        for c in contours:
            a = float(cv2.contourArea(c))
            if a < amin or a > amax:
                continue
            if a > best_area:
                best_area = a
                best = c
        if best is None:
            return np.zeros_like(binary), None
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, [best], -1, 255, thickness=cv2.FILLED)
        return mask, best

    _, o1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, o2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidates: List[Tuple[float, np.ndarray, Optional[np.ndarray]]] = []
    for raw in (o1, o2):
        opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel, iterations=1)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
        m, c = largest_mask(closed)
        area = float(cv2.countNonZero(m))
        candidates.append((area, m, c))

    candidates.sort(key=lambda t: t[0], reverse=True)
    for area, mask, contour in candidates:
        if area > 0:
            return HandSegmentationResult(mask=mask, contour=contour)
    return HandSegmentationResult(mask=np.zeros((h, w), dtype=np.uint8), contour=None)


def segment_hand_nir(
        frame_gray: np.ndarray,
        min_area_ratio: float = 0.01,
        max_area_ratio: float = 0.95,
        blur_ksize: int = 5,
        canny_sigma: float = 0.33,
        edge_dilate_iters: int = 2,
        edge_close_iters: int = 4,
) -> HandSegmentationResult:
    """Segment hand/arm in NIR using edges and hole fill (no background model).

    Pipeline: Gaussian blur → Canny (thresholds from median and ``canny_sigma``)
    → dilate/close edges → large morphological close to merge gaps → largest
    filled contour within area bounds → interior hole fill → light close.
    If no contour qualifies, falls back to Otsu-based intensity segmentation.

    :param frame_gray: Grayscale NIR frame (2D or single-/multi-channel convertible to gray).
    :type frame_gray: numpy.ndarray
    :param min_area_ratio: Minimum filled area as a fraction of image pixels.
    :type min_area_ratio: float, optional
    :param max_area_ratio: Maximum filled area as a fraction of image pixels.
    :type max_area_ratio: float, optional
    :param blur_ksize: Gaussian blur kernel size (odd, at least ``3``).
    :type blur_ksize: int, optional
    :param canny_sigma: Scales Canny bounds around the median intensity.
    :type canny_sigma: float, optional
    :param edge_dilate_iters: Dilation iterations on the edge map.
    :type edge_dilate_iters: int, optional
    :param edge_close_iters: Closing iterations on the dilated edges.
    :type edge_close_iters: int, optional

    :returns: Binary mask and contour, or Otsu fallback result.
    :rtype: HandSegmentationResult
    """
    _require_cv2()
    if frame_gray.ndim == 2:
        g = np.ascontiguousarray(frame_gray.astype(np.uint8, copy=False))
    else:
        g = _to_gray_u8(frame_gray)
    k = max(3, blur_ksize | 1)
    blur = cv2.GaussianBlur(g, (k, k), 0)
    h, w = blur.shape
    area_img = float(h * w)
    amin = min_area_ratio * area_img
    amax = max_area_ratio * area_img

    med = float(np.median(blur))
    sig = float(canny_sigma)
    lo = int(max(0.0, (1.0 - sig) * med))
    hi = int(min(255.0, (1.0 + sig) * med))
    if lo >= hi:
        lo, hi = 0, 255
    edges = cv2.Canny(blur, lo, hi)

    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thick = cv2.dilate(edges, k_edge, iterations=max(1, int(edge_dilate_iters)))
    closed = cv2.morphologyEx(
        thick, cv2.MORPH_CLOSE, k_edge, iterations=max(1, int(edge_close_iters))
    )

    # Merge gaps and thicken the boundary band so contour fill is a solid blob,
    # not a thin ring (ring + polygon fill often leaves only the outline visible).
    short_side = min(h, w)
    ks = max(9, min(31, short_side // 12))
    if ks % 2 == 0:
        ks += 1
    k_merge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    merged = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, k_merge, iterations=3)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Optional[np.ndarray] = None
    best_c: Optional[np.ndarray] = None
    best_fill = 0.0
    for c in contours:
        m_try = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(m_try, [c], -1, 255, thickness=cv2.FILLED)
        fill = float(cv2.countNonZero(m_try))
        if fill < amin or fill > amax:
            continue
        if fill > best_fill:
            best_fill = fill
            best = m_try
            best_c = c

    if best is not None and best_c is not None and best_fill > 0:
        filled = _fill_holes_u8(best)
        # Light close to smooth boundary after hole fill
        k_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, k_smooth, iterations=1)
        return HandSegmentationResult(mask=filled, contour=best_c)

    return _segment_hand_nir_otsu_fallback(blur, min_area_ratio, max_area_ratio)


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


def resize_mask_to_shape(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize a mask with nearest-neighbor interpolation (e.g. RGB crop → NIR crop size).

    :param mask: Single-channel mask.
    :type mask: numpy.ndarray
    :param height: Target height in pixels.
    :type height: int
    :param width: Target width in pixels.
    :type width: int

    :returns: Mask of shape ``(height, width)``; unchanged if size already matches.
    :rtype: numpy.ndarray
    """
    _require_cv2()
    if mask.shape[0] == height and mask.shape[1] == width:
        return mask
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def blend_rgb_mask_on_nir(
        nir_frame: np.ndarray,
        rgb_mask_cropped: np.ndarray,
        nir_crop_height: int,
        nir_crop_width: int,
        offset_x: int,
        color_rgb: Tuple[int, int, int] = (0, 255, 0),
        alpha: float = 0.35,
) -> np.ndarray:
    """Resize the RGB hand mask to the NIR crop size and blend a colored overlay on NIR.

    ``nir_frame`` is already cropped to the NIR region (2D grayscale or color).
    Horizontal alignment between RGB-derived mask and NIR uses ``offset_x`` in
    :py:func:`blend_overlay_rgb` (no separate shifted mask buffer).

    :param nir_frame: NIR crop (2D or 3D); if 2D, it is stacked to RGB for blending.
    :type nir_frame: numpy.ndarray
    :param rgb_mask_cropped: Hand mask in RGB crop space (same scaling as ``rgb_mask`` from RGB).
    :type rgb_mask_cropped: numpy.ndarray
    :param nir_crop_height: Target mask height (NIR crop height).
    :type nir_crop_height: int
    :param nir_crop_width: Target mask width (NIR crop width).
    :type nir_crop_width: int
    :param offset_x: Horizontal column offset passed to :py:func:`blend_overlay_rgb`.
    :type offset_x: int
    :param color_rgb: Overlay RGB tuple.
    :type color_rgb: tuple[int, int, int], optional
    :param alpha: Overlay blend strength (see :py:func:`blend_overlay_rgb`).
    :type alpha: float, optional

    :returns: RGB ``uint8`` image of the tinted NIR preview.
    :rtype: numpy.ndarray
    """
    m = resize_mask_to_shape(rgb_mask_cropped, nir_crop_height, nir_crop_width)
    if nir_frame.ndim == 2:
        vis = np.stack([nir_frame, nir_frame, nir_frame], axis=-1)
    else:
        vis = nir_frame
    return blend_overlay_rgb(
        vis,
        m,
        color_rgb=color_rgb,
        alpha=alpha,
        mask_offset_x=int(offset_x),
    )
