"""
Hand region segmentation for live preview.

- Optional **background model**: absdiff vs a stored empty scene (removes static
  glare/cones); initialize from the GUI when the scene is clear.
- **Fallback** (no background yet): NIR = Otsu + morphology; RGB = HSV skin band.

Outputs are uint8 masks in full sensor space; crop is applied in the GUI.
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
    mask: np.ndarray  # uint8, 0 / 255
    contour: Optional[np.ndarray] = None


def _require_cv2():
    if cv2 is None:
        raise ImportError("hand_segmentation requires OpenCV (pip install opencv-python)")


def _to_gray_u8(frame: np.ndarray) -> np.ndarray:
    """Single-channel or RGB → uint8 grayscale."""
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
    """Pick the largest contour whose area lies in [min, max] × image area."""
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
    """
    Foreground mask = pixels that differ from a reference background (empty scene).

    Uses luminance |frame − bg| thresholded, then morphology + largest blob.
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


def segment_hand_nir(
    frame_gray: np.ndarray,
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.95,
    blur_ksize: int = 5,
) -> HandSegmentationResult:
    """
    Segment hand-like foreground in NIR (grayscale or RGB → gray; no background model).

    Assumes the hand differs in brightness from the background; tries both
    Otsu polarities and keeps the largest contour within area bounds.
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


def segment_hand_rgb(
    frame_rgb: np.ndarray,
    min_area_ratio: float = 0.005,
    max_area_ratio: float = 0.9,
    *,
    ignore_green: bool = True,
    hsv_lower: Optional[Tuple[int, int, int]] = None,
    hsv_upper: Optional[Tuple[int, int, int]] = None,
) -> HandSegmentationResult:
    """
    Rough HSV skin segmentation for RGB (Bayer-demosaiced / RGB order as in worker).

    **ignore_green (default True):** The green channel is cleared before RGB→HSV
    because the vein overlay is drawn in green; we avoid having that overlay
    dominate skin-colored thresholds. Set ``ignore_green=False`` and retune
    ``hsv_lower`` / ``hsv_upper`` if you segment on unmodified live video.

    **hsv_lower / hsv_upper:** OpenCV HSV (H 0–179, S/V 0–255); defaults match
    the G-stripped pipeline—adjust when ``ignore_green`` is False.
    """
    _require_cv2()
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError("segment_hand_rgb expects H×W×3 RGB uint8")
    if ignore_green:
        prep = frame_rgb.copy()
        prep[:, :, 1] = 0
        hsv = cv2.cvtColor(prep, cv2.COLOR_RGB2HSV)
    else:
        hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    lower = np.array(
        hsv_lower if hsv_lower is not None else (0, 40, 50), dtype=np.uint8
    )
    upper = np.array(
        hsv_upper if hsv_upper is not None else (25, 255, 255), dtype=np.uint8
    )
    m = cv2.inRange(hsv, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = m.shape
    area_img = float(H * W)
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
    out = np.zeros_like(m)
    if best is not None:
        cv2.drawContours(out, [best], -1, 255, thickness=cv2.FILLED)
    return HandSegmentationResult(mask=out, contour=best)


def blend_overlay_rgb(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    color_rgb: Tuple[int, int, int] = (0, 255, 100),
    alpha: float = 0.35,
) -> np.ndarray:
    """Blend a semi-transparent color overlay (RGB frames, mask 0 / 255)."""
    out = frame_rgb.astype(np.float32, copy=False)
    c = np.array(color_rgb, dtype=np.float32)
    m = mask > 0
    out[m] = out[m] * (1.0 - alpha) + c * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_preview_rgb(
    mask: np.ndarray,
    color_rgb: Tuple[int, int, int] = (0, 255, 100),
    color_bg: Tuple[int, int, int] = (100, 100, 100)
) -> np.ndarray:
    """Solid color on black — for projector-only window."""
    h, w = mask.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[mask > 0] = color_rgb
    out[mask == 0] = color_bg 
    return out


def resize_mask_to_shape(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Nearest-neighbor resize so an RGB-crop mask can be overlaid on NIR crop dimensions."""
    _require_cv2()
    if mask.shape[0] == height and mask.shape[1] == width:
        return mask
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def shift_mask_horizontal(mask: np.ndarray, dx: int) -> np.ndarray:
    """
    Shift mask content horizontally; positive dx moves the mask toward the right
    (column index increases). Edge pixels become zero.
    """
    if dx == 0:
        return mask
    h, w = mask.shape[:2]
    out = np.zeros_like(mask)
    if dx > 0:
        if dx < w:
            out[:, dx:] = mask[:, :-dx]
    else:
        k = -dx
        if k < w:
            out[:, :-k] = mask[:, k:]
    return out


def blend_rgb_mask_on_nir(
    nir_frame: np.ndarray,
    rgb_mask_cropped: np.ndarray,
    nir_crop_height: int,
    nir_crop_width: int,
    offset_x: int,
    color_rgb: Tuple[int, int, int] = (0, 255, 100),
    alpha: float = 0.35,
) -> np.ndarray:
    """
    Resize the RGB hand mask to the NIR crop size, apply horizontal offset, blend on NIR.
    nir_frame is already cropped to the NIR region (2D or 3D).
    """
    m = resize_mask_to_shape(rgb_mask_cropped, nir_crop_height, nir_crop_width)
    m = shift_mask_horizontal(m, int(offset_x))
    if nir_frame.ndim == 2:
        vis = np.stack([nir_frame, nir_frame, nir_frame], axis=-1)
    else:
        vis = nir_frame
    return blend_overlay_rgb(vis, m, color_rgb=color_rgb, alpha=alpha)
