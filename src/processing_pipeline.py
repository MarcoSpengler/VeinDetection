"""Simple NIR-first pipeline helpers for live vein visualization."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def synchronize_spatial(rgb: np.ndarray, nir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Placeholder for RGB↔NIR alignment; live GUI applies crops/homographies earlier."""
    return rgb, nir


def segment_skin(rgb: np.ndarray) -> Optional[np.ndarray]:
    """Placeholder for skin mask from RGB; optional when caller already masks NIR."""
    _ = rgb
    return None


def extract_veins(nir: np.ndarray, skin_mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Compute a binary vein candidate mask from a preprocessed NIR frame."""
    if nir is None or nir.size == 0:
        return None
    # Local import keeps this module lightweight for non-OpenCV contexts.
    import cv2

    frame = np.ascontiguousarray(nir)
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    frame = frame.astype(np.uint8, copy=False)

    if skin_mask is not None and skin_mask.size > 0:
        mask = np.ascontiguousarray(skin_mask)
        if mask.shape[:2] != frame.shape[:2]:
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = ((mask > 127) * 255).astype(np.uint8)
    else:
        mask = np.full(frame.shape, 255, dtype=np.uint8)

    # Hair is often narrower than superficial veins. Multi-scale blackhat keeps
    # responses that are strong at a larger scale while down-weighting very fine
    # structures that dominate the narrow blackhat.
    k_narrow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    bh_narrow = cv2.morphologyEx(frame, cv2.MORPH_BLACKHAT, k_narrow).astype(np.int16)
    bh_wide = cv2.morphologyEx(frame, cv2.MORPH_BLACKHAT, k_wide).astype(np.int16)
    # Emphasize wider dark structures; subtract a fraction of the narrow response.
    vein_score = bh_wide - (bh_narrow * 35 // 100)
    vein_score = np.clip(vein_score, 0, 255).astype(np.uint8)
    vein_score = cv2.GaussianBlur(vein_score, (5, 5), 0)
    _, veins = cv2.threshold(vein_score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Drop hair-thin filaments on the binary mask.
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    veins = cv2.morphologyEx(veins, cv2.MORPH_OPEN, k_open)
    veins = _remove_small_components(veins, min_area=28)
    veins = cv2.bitwise_and(veins, mask)
    return np.ascontiguousarray(veins)


def _remove_small_components(binary: np.ndarray, min_area: int) -> np.ndarray:
    import cv2

    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def process_images(rgb: np.ndarray, nir: np.ndarray) -> dict[str, Any]:
    """Main entry: sync → skin (optional) → veins."""
    rgb, nir = synchronize_spatial(rgb, nir)
    skin = segment_skin(rgb)
    veins = extract_veins(nir, skin)  # use skin when you have it in NIR coords
    return {
        "rgb": rgb,
        "nir": nir,
        "skin_mask": skin,
        "vein_mask": veins,
    }
