"""RGB + NIR pipeline — stubs matching the sequence diagram; fill in over time."""

from __future__ import annotations
import numpy as np
import skimage.filters as skfilters
import cv2

from nir_preprocessing import preprocess_nir, apply_gauss


def _refine_binary_vein_mask(bin_u8: np.ndarray, close_k: int, min_component_area: int) -> np.ndarray:
    """Optional closing to bridge gaps; drop small CCs (hair / speckle). ``close_k``/area 0 = skip."""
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


def apply_tube_filters(nir: np.ndarray, frangi_sigmas, meijering_sigmas: tuple, sato_sigmas: tuple, scale_step: float,
                       alpha: float, beta: float, gamma: float, mask_type: int):  # -> np.ndarray:
    """
    Vein map or enhanced NIR for detection; optional mask in NIR space.
    """

    mask = 0
    f = 0
    m = 0
    s = 0
    if mask_type == 0 or mask_type == 3:
        mask = skfilters.frangi(nir, frangi_sigmas, scale_step=scale_step, alpha=alpha, beta=beta, gamma=gamma)
        f = mask
    elif mask_type == 1 or mask_type == 3 or mask_type == 4:
        mask = skfilters.meijering(nir, meijering_sigmas)
        m = mask
    elif mask_type == 2 or mask_type == 3 or mask_type == 4:
        mask = skfilters.sato(nir, sato_sigmas)
        s = mask

    if mask_type == 3:
        mask = np.clip((f * m * s) * 3, 0, 1)
    elif mask_type == 4:
        mask = np.clip((m * s) * 2, 0, 1)

    return np.ascontiguousarray(mask)


def process_images(nir: np.ndarray, mask: np.ndarray, frangi_sigmas=None, meijering_sigmas: tuple = (1, 2),
                   sato_sigmas: tuple = (1, 2), scale_step: float = 1, alpha: float = 1, beta: float = 1,
                   gamma: float = 1, vein_threshold: float = 0.10, hair_threshold: float = 0.2,
                   hair_mask_dilate_iters: int = 1, clip_limit: int = 2, grid_size: int = 11,
                   gauss_kernel_size: int = 13, gauss_std_x: float = 5, gauss_std_y: float = 5, bilateral_d: int = 5,
                   bilateral_sigma_color=25, bilateral_sigma_space=25, median_kernel_size=5,
                   morph_close_kernel_size=9, mask_type: int = 1,
                   vein_bin_close_size: int = 0, vein_min_component_area: int = 0):  # -> np.ndarray:
    """
    Takes NIR image and returns vein mask
    """

    preprocessed_nir = nir
    hair_mask = apply_tube_filters(preprocessed_nir, frangi_sigmas, meijering_sigmas, sato_sigmas, scale_step,
                                          alpha, beta, gamma, 1)
    hair_mask = (hair_mask > hair_threshold).astype(np.uint8)
    if hair_mask_dilate_iters > 0:
        _k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        hair_mask = cv2.dilate(hair_mask, _k, iterations=int(hair_mask_dilate_iters))
    hair_mask = hair_mask.astype(np.float32)
    _h, _w = int(nir.shape[0]), int(nir.shape[1])
    _hand = cv2.resize(mask, (_w, _h))
    _hand_bin = (_hand > 127).astype(np.float32)
    hair_mask = hair_mask * _hand_bin

    preprocessed_nir = preprocess_nir(nir, mask, clip_limit, grid_size, gauss_kernel_size, gauss_std_x, gauss_std_y,
                                      bilateral_d, bilateral_sigma_color, bilateral_sigma_space, median_kernel_size,
                                      morph_close_kernel_size, hair_mask)

    if frangi_sigmas is None:
        frangi_sigmas = [4]

    vein_mask = apply_tube_filters(preprocessed_nir, frangi_sigmas, meijering_sigmas, sato_sigmas, scale_step,
                                          alpha, beta, gamma, mask_type)
    vein_mask = apply_gauss(vein_mask, 11, 5, 5)
    vein_u8 = (vein_mask > vein_threshold).astype(np.uint8)
    vein_u8 = _refine_binary_vein_mask(vein_u8, int(vein_bin_close_size), int(vein_min_component_area))
    vein_mask = vein_u8.astype(np.float32)

    mask = vein_mask - hair_mask
    #mask = (mask > threshold).astype(np.float32)

    return np.ascontiguousarray(mask)


def mask_to_image(mask: np.ndarray) -> np.ndarray:
    """
    transforms a mask ranged 0-1 into a greyscale image ranged 0-255
    """
    image = np.clip(mask * 255, 0, 255).astype(np.uint8)
    return image


if __name__ == "__main__":
    i = cv2.imread("../save_dir/cam2/marco_nir.png")
    i = cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)
    seg = np.full_like(i, 255, dtype=np.uint8)
    ma = process_images(i, seg, frangi_sigmas=[4])
    i = preprocess_nir(i, seg)
    cv2.imwrite("../save_dir/processed_images/mask4.png", mask_to_image(ma))
    cv2.imwrite("../save_dir/processed_images/input.png", i)
