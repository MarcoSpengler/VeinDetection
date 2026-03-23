"""
Hand region segmentation for live preview.

NIR: intensity-based mask (Otsu + morphology + largest plausible contour).
RGB: HSV skin-tone band (rough; good enough for overlay debugging).

Outputs are uint8 masks in the same resolution as the input frame (full sensor
space). Downstream mapping/crop uses camera_calibration.apply_crop.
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
    """IDS frames may be 1- or 3-channel; segmentation always uses luminance."""
    _require_cv2()
    if frame.ndim == 2:
        return np.ascontiguousarray(frame.astype(np.uint8, copy=False))
    if frame.ndim == 3:
        ch = frame.shape[2]
        if ch == 1:
            return np.ascontiguousarray(frame[:, :, 0].astype(np.uint8, copy=False))
        if ch >= 3:
            return cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)
    raise ValueError(f"unsupported frame shape {frame.shape}")


def _largest_contour_mask(
    binary: np.ndarray,
    area_img: float,
    min_area_ratio: float,
    max_area_ratio: float,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0.0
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


def _merge_contour_mask(
    binary: np.ndarray,
    area_img: float,
    min_area_ratio: float,
    max_area_ratio: float,
) -> np.ndarray:
    """Fill all external contours in range; if empty, relax max area and retry."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    amin = min_area_ratio * area_img
    amax = max_area_ratio * area_img

    def fill(amax_use: float) -> np.ndarray:
        mask = np.zeros_like(binary)
        for c in contours:
            a = float(cv2.contourArea(c))
            if a < amin or a > amax_use:
                continue
            cv2.drawContours(mask, [c], -1, 255, thickness=cv2.FILLED)
        return mask

    m = fill(amax)
    if cv2.countNonZero(m) > 0:
        return m
    m = fill(area_img)  # drop max — keep only min area (reject speckle)
    return m


def segment_hand_nir(
    frame: np.ndarray,
    min_area_ratio: float = 0.0015,
    max_area_ratio: float = 0.98,
    blur_ksize: int = 5,
) -> HandSegmentationResult:
    """
    Segment hand-like foreground in NIR (any channel count → grayscale).

    Tries Otsu (both polarities), then adaptive threshold, with morphology and
    contour selection. Many NIR setups have low contrast; fallbacks avoid an
    empty mask when possible.
    """
    g = _to_gray_u8(frame)
    k = max(3, blur_ksize | 1)
    blur = cv2.GaussianBlur(g, (k, k), 0)
    h, w = blur.shape
    area_img = float(h * w)

    kernel_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_l = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    def refine(raw: np.ndarray) -> np.ndarray:
        # Light denoise, then close gaps (avoid aggressive open — it can erase thin regions).
        opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel_s, iterations=1)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_l, iterations=2)

    attempts: List[np.ndarray] = []

    _, o1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, o2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    for raw in (o1, o2):
        attempts.append(refine(raw))

    block = max(15, min(blur.shape) // 16 | 1)
    if block % 2 == 0:
        block += 1
    a1 = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_GAUSSIAN_C, cv2.THRESH_BINARY, block, -4
    )
    a2 = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, -4
    )
    for raw in (a1, a2):
        attempts.append(refine(raw))

    best_mask: Optional[np.ndarray] = None
    best_contour: Optional[np.ndarray] = None
    best_area = 0.0

    for binary in attempts:
        m1, c1 = _largest_contour_mask(binary, area_img, min_area_ratio, max_area_ratio)
        a1 = float(cv2.countNonZero(m1))
        if a1 > best_area:
            best_area = a1
            best_mask, best_contour = m1, c1

        m2 = _merge_contour_mask(binary, area_img, min_area_ratio, max_area_ratio)
        a2 = float(cv2.countNonZero(m2))
        if a2 > best_area:
            best_area = a2
            best_mask, best_contour = m2, None

    if best_mask is not None and best_area > 0:
        return HandSegmentationResult(mask=best_mask, contour=best_contour)

    return HandSegmentationResult(mask=np.zeros((h, w), dtype=np.uint8), contour=None)


def segment_hand_rgb(
    frame_rgb: np.ndarray,
    min_area_ratio: float = 0.002,
    max_area_ratio: float = 0.95,
) -> HandSegmentationResult:
    """
    Rough HSV skin segmentation for RGB (worker delivers RGB after BGR flip).
    Uses two hue bands (wraps at red) and relaxed S/V for darker skin / poor light.
    """
    _require_cv2()
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] < 3:
        raise ValueError("segment_hand_rgb expects H×W×3 (or more) RGB uint8")
    rgb = np.ascontiguousarray(frame_rgb[:, :, :3])
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Hue 0–25 and 160–180 (red/copper), relaxed saturation/value.
    m0 = cv2.inRange(hsv, np.array([0, 20, 35], dtype=np.uint8), np.array([35, 255, 255], dtype=np.uint8))
    m1 = cv2.inRange(hsv, np.array([160, 20, 35], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    m = cv2.bitwise_or(m0, m1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)

    H, W = m.shape
    area_img = float(H * W)
    amin = min_area_ratio * area_img
    amax = max_area_ratio * area_img

    merged = _merge_contour_mask(m, area_img, min_area_ratio, max_area_ratio)
    if cv2.countNonZero(merged) > 0:
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = max(contours, key=lambda c: cv2.contourArea(c), default=None)
        return HandSegmentationResult(mask=merged, contour=best)

    # Last resort: any skin pixels (noisy but visible for debugging).
    if cv2.countNonZero(m) > 0:
        return HandSegmentationResult(mask=m, contour=None)

    return HandSegmentationResult(mask=np.zeros_like(m), contour=None)


def blend_overlay_rgb(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    color_rgb: Tuple[int, int, int] = (0, 255, 100),
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend a semi-transparent color overlay (RGB frames, mask 0 / 255)."""
    out = frame_rgb.astype(np.float32, copy=True)
    c = np.array(color_rgb, dtype=np.float32)
    m = mask > 0
    out[m] = out[m] * (1.0 - alpha) + c * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_preview_rgb(
    mask: np.ndarray,
    color_rgb: Tuple[int, int, int] = (0, 255, 100),
) -> np.ndarray:
    """Solid color on black — for projector-only window."""
    h, w = mask.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[mask > 0] = color_rgb
    return out
