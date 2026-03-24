"""NIR preprocessing — implement steps here (CLAHE, masking, etc.)."""

import numpy as np
import cv2

# OpenCV `cv2` uses NumPy arrays as images: dtype uint8, shape (H, W) grayscale
# or (H, W, 3) for color. That is exactly what the camera hands you after crop,
# so you can use `nir` directly with cv2 (CLAHE, GaussianBlur, …). If you use
# cv2.cvtColor, note the GUI path uses RGB order for multi-channel frames.


def preprocess_nir(nir: np.ndarray, mask: np.ndarray, clip_limit: int = 4, grid_size: int = 8, gauss_kernel_size: int = 5) -> np.ndarray:
    """
    `nir` is a normal image array (uint8), suitable as input to cv2 functions.

    Return the processed image in the same layout you need for the GUI (e.g. still
    uint8, same shape, or 2D gray if you convert).
    """

    processed_nir = nir
    processed_nir = apply_mask(processed_nir, mask)
    processed_nir = apply_clahe(processed_nir, clip_limit, grid_size)
    processed_nir = apply_gauss(processed_nir, gauss_kernel_size)

    return np.ascontiguousarray(processed_nir)


def apply_mask(nir: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    applies mask to nir image to ignore non-area of interest pixels in future steps
    """
    # TODO: apply mask to nir image
    return nir


def apply_clahe(nir: np.ndarray, clip_limit: int, grid_size: int) -> np.ndarray:
    """
    applies clahe algorithm for contrast enhancement to nir image
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    clahe_img = np.clip(clahe.apply(nir), 0, 255).astype(np.uint8)

    return np.ascontiguousarray(clahe_img)


def apply_gauss(nir: np.ndarray, kernel_size: int) -> np.ndarray:
    """
    applies gaussian blur to nir image
    """
    k = max(1, int(kernel_size))
    if k % 2 == 0:
        k += 1
    gauss_image = cv2.GaussianBlur(nir, (k, k), 0)

    return np.ascontiguousarray(gauss_image)