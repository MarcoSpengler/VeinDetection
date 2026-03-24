"""NIR preprocessing — implement steps here (CLAHE, masking, etc.)."""

import numpy as np
import cv2

# OpenCV `cv2` uses NumPy arrays as images: dtype uint8, shape (H, W) grayscale
# or (H, W, 3) for color. That is exactly what the camera hands you after crop,
# so you can use `nir` directly with cv2 (CLAHE, GaussianBlur, …). If you use
# cv2.cvtColor, note the GUI path uses RGB order for multi-channel frames.


def preprocess_nir(nir: np.ndarray, clip_limit: int = 40, grid_size: int = 8) -> np.ndarray:
    """
    `nir` is a normal image array (uint8), suitable as input to cv2 functions.

    Return the processed image in the same layout you need for the GUI (e.g. still
    uint8, same shape, or 2D gray if you convert).
    """

    processed_nir = nir
    processed_nir = apply_clahe(nir, clip_limit, grid_size)

    return np.ascontiguousarray(processed_nir)


def apply_clahe(nir: np.ndarray, clip_limit: int, grid_size: int):
    """
    applies clahe algorithm for contrast enhancement to nir image
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    clahe_img = np.clip(clahe.apply(nir), 0, 255).astype(np.uint8)

    return np.ascontiguousarray(clahe_img)