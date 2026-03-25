"""RGB + NIR pipeline — stubs matching the sequence diagram; fill in over time."""

from __future__ import annotations
from typing import Any, Optional
import numpy as np
import skimage.filters as skfilters
import cv2

from nir_preprocessing import preprocess_nir


def apply_tube_filters(nir: np.ndarray, frangi_sigmas, meijering_sigmas: tuple, sato_sigmas: tuple, scale_step: float,
                  alpha: float, beta: float, gamma: float):  # -> np.ndarray:
    """
    Vein map or enhanced NIR for detection; optional mask in NIR space.
    """

    f = skfilters.frangi(nir, frangi_sigmas, scale_step=scale_step, alpha=alpha, beta=beta, gamma=gamma)
    m = skfilters.meijering(nir, meijering_sigmas)
    s = skfilters.sato(nir, sato_sigmas)
    fms = f * m * s
    ms = s * m

    return np.ascontiguousarray(f), np.ascontiguousarray(m), np.ascontiguousarray(
        s), np.ascontiguousarray(ms), np.ascontiguousarray(fms)


def process_images(nir: np.ndarray, mask: np.ndarray, frangi_sigmas=None, meijering_sigmas: tuple = (1, 2),
                   sato_sigmas: tuple = (1, 2), scale_step: float = 1, alpha: float = 1, beta: float = 1,
                   gamma: float = 1, threshold: float = 0.5, clip_limit: int = 2, grid_size: int = 11,
                   gauss_kernel_size: int = 13, gauss_std_x: float = 5, gauss_std_y: float = 5, bilateral_d: int = 5,
                   bilateral_sigma_color=25, bilateral_sigma_space=25, median_kernel_size=5,
                   morph_close_kernel_size=9):  # -> np.ndarray:
    """
    Takes NIR image and returns vein mask
    """

    preprocessed_nir = nir
    preprocessed_nir = preprocess_nir(nir, mask, clip_limit, grid_size, gauss_kernel_size, gauss_std_x, gauss_std_y,
                                      bilateral_d, bilateral_sigma_color, bilateral_sigma_space, median_kernel_size,
                                      morph_close_kernel_size)



    if frangi_sigmas is None:
        frangi_sigmas = [4]

    f, m, s, ms, fsm = apply_tube_filters(preprocessed_nir, frangi_sigmas, meijering_sigmas, sato_sigmas, scale_step,
                                        alpha, beta, gamma)


    return np.ascontiguousarray(fr), np.ascontiguousarray(me), np.ascontiguousarray(sa), np.ascontiguousarray(
        sm), np.ascontiguousarray(fsm)


def mask_to_image (mask: np.ndarray) -> np.ndarray:
    """
    transforms a mask ranged 0-1 into a greyscale image ranged 0-255
    """
    image = np.clip(mask * 255, 0, 255).astype(np.uint8)
    return image


image = cv2.imread("../save_dir/cam2/marco_nir.png")
image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
mask = np.full_like(image, 255, dtype=np.uint8)
frangi, meijering, sato, sm, fsm = process_images(image, mask, frangi_sigmas=[4])
image = preprocess_nir(image, mask)
cv2.imwrite("../save_dir/processed_images/frangi.png", frangi)
cv2.imwrite("../save_dir/processed_images/meijering.png", meijering)
cv2.imwrite("../save_dir/processed_images/sato.png", sato)
cv2.imwrite("../save_dir/processed_images/input.png", image)
cv2.imwrite("../save_dir/processed_images/sm.png", sm)
cv2.imwrite("../save_dir/processed_images/fsm.png", fsm)
