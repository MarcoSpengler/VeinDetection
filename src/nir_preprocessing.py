"""NIR preprocessing — implement steps here (CLAHE, masking, etc.)."""

from __future__ import annotations

import numpy as np
import cv2
import skimage.filters as skfilters

# OpenCV `cv2` uses NumPy arrays as images: dtype uint8, shape (H, W) grayscale
# or (H, W, 3) for color. That is exactly what the camera hands you after crop,
# so you can use `nir` directly with cv2 (CLAHE, GaussianBlur, …). If you use
# cv2.cvtColor, note the GUI path uses RGB order for multichannel frames.


def _inpaint_hair_before_clahe(nir: np.ndarray, hair_mask: np.ndarray | None) -> np.ndarray:
    """
    Replace hair pixels with inpainted skin-like values so CLAHE tiles are not driven by hair contrast.
    hair_mask: same H×W as nir; >0.5 marks hair (already limited to hand / ROI if caller applies that).
    """
    if hair_mask is None:
        return nir
    h, w = nir.shape[:2]
    hm = hair_mask
    if hm.shape[:2] != (h, w):
        hm = cv2.resize(hm.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    mask_u8 = (hm > 0.5).astype(np.uint8) * 255
    if int(mask_u8.max()) == 0:
        return nir
    return cv2.inpaint(nir, mask_u8, 3, cv2.INPAINT_TELEA)


def preprocess_nir(nir: np.ndarray, mask: np.ndarray, clip_limit: int = 2, grid_size: int = 11,
                   gauss_kernel_size: int = 13, gauss_std_x: float = 5, gauss_std_y: float = 5, bilateral_d: int = 5,
                   bilateral_sigma_color=25,
                   bilateral_sigma_space=25, median_kernel_size=5, morph_close_kernel_size=5,
                   hair_mask: np.ndarray | None = None) -> np.ndarray:
    """
    `nir` is a normal image array (uint8), suitable as input to cv2 functions.

    Return the processed image in the same layout you need for the GUI (e.g. still
    uint8, same shape, or 2D gray if you convert).
    """

    processed_nir = nir
    processed_nir = apply_mask(processed_nir, mask)
    processed_nir = apply_morph_close(processed_nir, morph_close_kernel_size)
    processed_nir = apply_gauss(processed_nir, gauss_kernel_size, gauss_std_x, gauss_std_y)
    processed_nir = apply_2dfilter(processed_nir)
    processed_nir = _inpaint_hair_before_clahe(processed_nir, hair_mask)
    processed_nir = apply_clahe(processed_nir, clip_limit, grid_size)
    processed_nir = apply_bilateral(processed_nir, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
    # processed_nir = apply_median(processed_nir, median_kernel_size)

    return np.ascontiguousarray(processed_nir)


def apply_mask(nir: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    applies mask to nir image to ignore non-area of interest pixels in future steps
    """
    nir_x = nir.shape[1]
    nir_y = nir.shape[0]
    resized_mask = cv2.resize(mask, (nir_x, nir_y))
    # Binary 0/255 mask; avoid uint8 multiply overflow (e.g. 200 * 255).
    m = (resized_mask > 127).astype(np.float32)
    return np.clip(nir.astype(np.float32) * m, 0, 255).astype(np.uint8)


def apply_clahe(nir: np.ndarray, clip_limit: int, grid_size: int) -> np.ndarray:
    """
    applies clahe algorithm for contrast enhancement to nir image
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    clahe_img = np.clip(clahe.apply(nir), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(clahe_img)


def apply_gauss(nir: np.ndarray, kernel_size: int, std_x: float, std_y: float) -> np.ndarray:
    """
    applies gaussian blur to nir image
    """
    gauss_image = cv2.GaussianBlur(nir, (kernel_size, kernel_size), std_x, std_y)
    return np.ascontiguousarray(gauss_image)


def apply_bilateral(nir: np.ndarray, d: int, sigma_color: int, sigma_space: int) -> np.ndarray:
    """
    applies bilateral filter to nir image
    """
    bilateral_image = cv2.bilateralFilter(nir, d, sigma_color, sigma_space)
    return np.ascontiguousarray(bilateral_image)


def apply_median(nir: np.ndarray, kernel_size: int) -> np.ndarray:
    """
    applies median filter to nir image
    """
    median_image = cv2.medianBlur(nir, kernel_size)
    return np.ascontiguousarray(median_image)


def apply_morph_close(nir: np.ndarray, kernel_size: int) -> np.ndarray:
    """
    applies morphological close to nir image
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    morph_close_nir = cv2.morphologyEx(nir, cv2.MORPH_CLOSE, kernel)
    return np.ascontiguousarray(morph_close_nir)


def apply_2dfilter (nir: np.ndarray) -> np.ndarray:
    """
    applies 2D filter to nir image to sharpen it
    """
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened_image = cv2.filter2D(nir, -1, kernel)
    return sharpened_image