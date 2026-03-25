"""Simple NIR-first pipeline helpers for live vein visualization."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np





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

    # Veins appear as darker line-like structures in NIR.
    # Blackhat emphasizes those dark thin structures on brighter background.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    blackhat = cv2.morphologyEx(frame, cv2.MORPH_BLACKHAT, kernel)
    blackhat = cv2.GaussianBlur(blackhat, (5, 5), 0)
    _, veins = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    veins = cv2.bitwise_and(veins, mask)
    return np.ascontiguousarray(veins)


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
