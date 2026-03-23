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


def segment_hand_nir(
    frame_gray: np.ndarray,
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.95,
    blur_ksize: int = 5,
) -> HandSegmentationResult:
    """
    Segment hand-like foreground in NIR grayscale.

    Assumes the hand differs in brightness from the background; tries both
    Otsu polarities and keeps the largest contour within area bounds.
    """
    _require_cv2()
    if frame_gray.ndim != 2:
        raise ValueError("segment_hand_nir expects a single-channel image")
    g = frame_gray.astype(np.uint8, copy=False)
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
) -> HandSegmentationResult:
    """
    Rough HSV skin segmentation for RGB (Bayer-demosaiced / RGB order as in worker).
    """
    _require_cv2()
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError("segment_hand_rgb expects H×W×3 RGB uint8")
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    # Broad skin range; tune per setup if needed.
    lower = np.array([0, 40, 50], dtype=np.uint8)
    upper = np.array([25, 255, 255], dtype=np.uint8)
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
) -> np.ndarray:
    """Solid color on black — for projector-only window."""
    h, w = mask.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[mask > 0] = color_rgb
    return out
