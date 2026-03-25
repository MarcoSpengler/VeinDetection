"""RGB + NIR pipeline — receives NIR image and segmentation mask and returns vein mask
preprocessing and vein-segmentation

OpenCV `cv2` uses NumPy arrays as images: dtype uint8, shape (H, W) grayscale
or (H, W, 3) for color. That is exactly the format the camera frames are in,
so we can use the frames for cv2 functions (CLAHE, GaussianBlur, etc.) without reshaping them.
In case cv2.cvtColor is used, note the GUI path uses RGB order for multichannel frames.

Unless stated otherwise, all functions return a NumPy array in the shape of a cv2 image (= the shape of a camera frame)
"""

from __future__ import annotations
import numpy as np
import cv2
import skimage.filters as skfilters
from skimage.filters import meijering


def process_images(nir: np.ndarray, mask: np.ndarray, sigma: int = 4, frangi_alpha: float = 0.5,
                   frangi_beta: float = 0.5, frangi_gamma: float = None,
                   vein_threshold: float = 0.10, hair_threshold: float = 0.2,
                   hair_mask_dilate_iters: int = 1, hair_mask_kernel_size: int = 3, clahe_clip_limit: int = 2,
                   clahe_grid_size: int = 11,
                   gauss_kernel_size: int = 13, gauss_std: float = 5, bilateral_d: int = 5,
                   bilateral_sigma_color=25, bilateral_sigma_space=25, median_kernel_size=5,
                   morph_close_kernel_size=9, mask_type: int in [0, 1, 2] = 1,
                   vein_bin_close_size: int = 0, vein_min_component_area: int = 0):  # -> np.ndarray:
    """
    Receives a NIR image, ROI segmentation mask, and processing parameters, and returns a vein mask.

    return: binary mask in shape of input image

    TODO: give input parameters in dictionary format and change the function call in camera_app.py accordingly
    TODO: reduce non-default input parameters to a minimum
    """

    preprocessed_nir = preprocess_nir(nir, mask, clahe_clip_limit, clahe_grid_size, gauss_kernel_size, gauss_std,
                                      bilateral_d, bilateral_sigma_color, bilateral_sigma_space, median_kernel_size,
                                      morph_close_kernel_size, hair_mask_dilate_iters, hair_mask_kernel_size,
                                      hair_threshold)

    if mask_type == 0:
        vein_mask = skfilters.frangi(preprocessed_nir, sigmas=range(1, sigma, 1), alpha=frangi_alpha, beta=frangi_beta,
                                     gamma=frangi_gamma)
    elif mask_type == 1:
        vein_mask = skfilters.meijering(preprocessed_nir, sigmas=range(1, sigma))
    elif mask_type == 2:
        vein_mask = skfilters.sato(preprocessed_nir, sigmas=range(1, sigma))
    else:
        vein_mask = preprocessed_nir

    vein_mask = apply_gauss(vein_mask, 11, 5, 5)
    vein_u8 = (vein_mask > vein_threshold).astype(np.uint8)
    vein_u8 = refine_binary_vein_mask(vein_u8, vein_bin_close_size, vein_min_component_area)
    vein_mask = vein_u8.astype(np.float32)

    return np.ascontiguousarray(vein_mask)


def preprocess_nir(nir: np.ndarray, segmentation_mask: np.ndarray, clahe_clip_limit: int = 2, clahe_grid_size: int = 11,
                   gauss_kernel_size: int = 13, gauss_std: float = 5, bilateral_d: int = 5,
                   bilateral_sigma_color: int = 25,
                   bilateral_sigma_space: int = 25, median_kernel_size: int = 5, morph_close_kernel_size: int = 5,
                   hair_dilation_iters: int = 1, hair_mask_kernel_size: int = 3,
                   hair_mask_threshold: float = 0.2) -> np.ndarray:
    """
    Applies several pre-processing steps to the input frame and returns the processed image in the same shape and range.
    """

    # drop all values outside of ROI (segmentation_mask)
    cropped_nir = apply_mask(nir, segmentation_mask)
    # raw image fed into a meijering filter yields a mask that marks dark hair, but not veins, which can be used
    # to reduce hair-induced noise
    hair_mask = generate_hair_mask(cropped_nir, hair_mask_threshold, hair_dilation_iters, hair_mask_kernel_size)

    # main pre-processing steps: morphological closing, gaussian blur, sharpening (with 2d convolution),
    # inpainting hair (apply hair mask and refill deleted pixels), clahe (contrast increase), bilateral blur
    processed_nir = cropped_nir
    processed_nir = apply_morph_close(processed_nir, morph_close_kernel_size)
    processed_nir = apply_gauss(processed_nir, gauss_kernel_size, gauss_std)
    processed_nir = apply_2dfilter(processed_nir)
    processed_nir = inpaint_hair(processed_nir, hair_mask)
    processed_nir = apply_clahe(processed_nir, clahe_clip_limit, clahe_grid_size)
    processed_nir = apply_bilateral(processed_nir, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
    # processed_nir = apply_median(processed_nir, median_kernel_size)

    return np.ascontiguousarray(processed_nir)


def mask_to_image(mask: np.ndarray) -> np.ndarray:
    """
    transforms a mask ranged 0-1 into a greyscale image ranged 0-255
    for testing purposes only
    """
    image = np.clip(mask * 255, 0, 255).astype(np.uint8)
    return image


def refine_binary_vein_mask(bin_u8: np.ndarray, close_k: int, min_component_area: int) -> np.ndarray:
    """
    Optional closing to bridge gaps; drop small CCs (hair / speckle). ``close_k``/area 0 = skip.
    """
    out = bin_u8
    if close_k >= 3:
        k = close_k | 1
        ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, ell, iterations=1)
    if min_component_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        cleaned = np.zeros_like(out)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_component_area:
                cleaned[labels == i] = 1
        out = cleaned
    return out


def inpaint_hair(nir: np.ndarray, hair_mask: np.ndarray | None) -> np.ndarray:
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


def generate_hair_mask(nir: np.ndarray, threshold: float = 0.2, dilate_iters: int = 1, kernel_size=3) -> np.ndarray:
    """
    generates binary hair mask from unprocessed nir image
    """
    hair_mask = skfilters.meijering(nir, (1, 2))
    hair_mask = (hair_mask > threshold).astype(np.uint8)

    if dilate_iters > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        hair_mask = cv2.dilate(hair_mask, k, iterations=dilate_iters)
    hair_mask = hair_mask.astype(np.float32)
    return hair_mask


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


def apply_gauss(nir: np.ndarray, kernel_size: int, std: float) -> np.ndarray:
    """
    applies gaussian blur to nir image
    """
    gauss_image = cv2.GaussianBlur(nir, (kernel_size, kernel_size), sigmaX=std)
    return np.ascontiguousarray(gauss_image)


def apply_bilateral(nir: np.ndarray, d: int, sigma_color: int, sigma_space: int) -> np.ndarray:
    """
    applies bilateral blur to nir image
    """
    bilateral_image = cv2.bilateralFilter(nir, d, sigma_color, sigma_space)
    return np.ascontiguousarray(bilateral_image)


def apply_median(nir: np.ndarray, kernel_size: int) -> np.ndarray:
    """
    applies median blur to nir image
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


def apply_2dfilter(nir: np.ndarray) -> np.ndarray:
    """
    applies 2D filter to nir image to sharpen it
    """
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened_image = cv2.filter2D(nir, -1, kernel)
    return sharpened_image


if __name__ == "__main__":
    im = cv2.imread("../save_dir/cam2/marco_nir.png")
    im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    seg = np.full_like(im, 255, dtype=np.uint8)
    vm = process_images(im, seg, mask_type=2, sigma=2, vein_threshold=0.1)
    hm = generate_hair_mask(im)
    im = preprocess_nir(im, seg)
    cv2.imwrite("../save_dir/processed_images/vein_mask.png", mask_to_image(vm))
    cv2.imwrite("../save_dir/processed_images/hair_mask.png", mask_to_image(hm))
    cv2.imwrite("../save_dir/processed_images/processed_image.png", im)
