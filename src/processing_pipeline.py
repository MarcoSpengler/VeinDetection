"""RGB + NIR pipeline — receives NIR image and segmentation mask and returns vein mask
preprocessing and vein-segmentation

OpenCV `cv2` uses NumPy arrays as images: dtype uint8, shape (H, W) grayscale
or (H, W, 3) for color. That is exactly the format the camera frames are in,
so we can use the frames for cv2 functions (CLAHE, GaussianBlur, etc.) without reshaping them.
In case cv2.cvtColor is used, note the GUI path uses RGB order for multichannel frames.

Unless stated otherwise, all functions return a NumPy array in the shape of a cv2 image (= the shape of a camera frame)
"""

from __future__ import annotations
from hand_segmentation import segment_hand_from_background
from camera_calibration import apply_crop
from camera_calibration import CropRect
import numpy as np
import cv2
import skimage.filters as skfilters


def process_images(nir: np.ndarray, mask: np.ndarray, min_sigma: int = 4, max_sigma: int = 4, frangi_alpha: float = 1,
                   frangi_beta: float = 1, frangi_gamma: float = 1, vein_threshold: float = 0.015,
                   hair_threshold: float = 0.2, hair_mask_dilate_iters: int = 1, hair_mask_kernel_size: int = 3,
                   clahe_clip_limit: int = 10, clahe_grid_size: int = 4, first_gauss_kernel_size: int = 13,
                   first_gauss_std: float = 5, second_gauss_kernel_size: int = 5, second_gauss_std: int = 5,
                   morph_close_kernel_size: int = 5, vein_bin_close_size: int = 0,
                   vein_open_kernel_size: int = 0,
                   vein_min_component_area: int = 400) -> np.ndarray:
    """
    Process a near-infrared (NIR) image to enhance and extract vein-like structures.
    Suppress hair artifacts and noise.

    Main function handling the entire processing pipeline, to be called in frontend processes.

    The pipeline performs (in order):

    * Call preprocessing pipeline to process input NIR image and generate hair mask
      (see :py:func:`preprocess_nir`)
    * Create vessel likelihood mask using a Frangi filter
    * Create binary vessel mask by thresholding
    * Subtract binary hair mask from the binary vein mask (before morphology / area filter)
    * Optionally close, open, and drop small connected components (see :py:func:`refine_binary_vein_mask`)

    :param nir: Input NIR image (grayscale).
    :type nir: numpy.ndarray

    :param mask: Binary mask specifying the region of interest.
    :type mask: numpy.ndarray

    :param min_sigma: Minimum scale for Frangi filter.
    :type min_sigma: int, optional

    :param max_sigma: Maximum scale for Frangi filter.
    :type max_sigma: int, optional

    :param frangi_alpha: Frangi filter parameter controlling sensitivity to plate-like structures.
    :type frangi_alpha: float, optional

    :param frangi_beta: Frangi filter parameter controlling sensitivity to blob-like structures.
    :type frangi_beta: float, optional

    :param frangi_gamma: Frangi filter parameter controlling sensitivity to noise.
    :type frangi_gamma: float, optional

    :param vein_threshold: Threshold applied to Frangi output to create binary vein mask.
    :type vein_threshold: float, optional

    :param hair_mask_dilate_iters: Number of dilation iterations applied to the hair mask.
    :type hair_mask_dilate_iters: int, optional

    :param hair_mask_kernel_size: Kernel size used for hair mask dilation.
    :type hair_mask_kernel_size: int, optional

    :param hair_threshold: Threshold applied to Meijering output to create binary hair mask.
    :type hair_threshold: float, optional

    :param clahe_clip_limit: Clip limit for CLAHE contrast enhancement.
    :type clahe_clip_limit: int, optional

    :param clahe_grid_size: Grid size for CLAHE contrast enhancement.
    :type clahe_grid_size: int, optional

    :param first_gauss_kernel_size: Kernel size for the first Gaussian blur.
    :type first_gauss_kernel_size: int, optional

    :param first_gauss_std: Standard deviation for the first Gaussian blur.
    :type first_gauss_std: float, optional

    :param second_gauss_kernel_size: Kernel size for the second Gaussian blur.
    :type second_gauss_kernel_size: int, optional

    :param second_gauss_std: Standard deviation for the second Gaussian blur.
    :type second_gauss_std: int, optional

    :param morph_close_kernel_size: Kernel size for morphological closing.
    :type morph_close_kernel_size: int, optional

    :param vein_bin_close_size: Kernel size for closing the final binary vein mask.
    :type vein_bin_close_size: int, optional

    :param vein_open_kernel_size: Kernel size for morphological opening on the binary
        vein mask after closing. Removes small isolated islands (noise / hair specks).
        ``0`` disables opening; use ``3`` or ``5`` for light cleanup.
    :type vein_open_kernel_size: int, optional

    :param vein_min_component_area: Minimum area threshold to retain connected
                                    components in the vein mask.
    :type vein_min_component_area: int, optional

    :returns: Binary mask highlighting vein structures in the input NIR image,
              where veins are marked as 1.
    :rtype: numpy.ndarray
    """

    preprocessed_nir, hair_mask = preprocess_nir(nir, mask, clahe_clip_limit, clahe_grid_size, first_gauss_kernel_size,
                                                 first_gauss_std, second_gauss_kernel_size, second_gauss_std,
                                                 morph_close_kernel_size, hair_mask_dilate_iters, hair_mask_kernel_size,
                                                 hair_threshold)


    cv2.imwrite('../save_dir/marco_pipeline_outputs/9_preprocessed_image.png', preprocessed_nir)
    cv2.imwrite('../save_dir/marco_pipeline_outputs/3_hair_mask.png', mask_to_image(hair_mask))

    lo = max(1, int(min_sigma))
    hi = max(lo, int(max_sigma))
    sigmas = [lo] if lo == hi else list(range(lo, hi + 1))
    vein_mask = skfilters.frangi(preprocessed_nir, sigmas=sigmas, alpha=frangi_alpha,
                                 beta=frangi_beta, gamma=frangi_gamma)

    cv2.imwrite('../save_dir/marco_pipeline_outputs/10_frangi_output.png', mask_to_image(vein_mask))

    vein_mask = apply_gauss(vein_mask, 11, 5)
    vein_u8 = (vein_mask > vein_threshold).astype(np.uint8)
    vm = np.clip(vein_u8.astype(np.float32) - hair_mask, 0.0, 1.0)
    vein_u8 = (vm > 0.5).astype(np.uint8)
    vein_u8 = refine_binary_vein_mask(
        vein_u8,
        vein_bin_close_size,
        vein_min_component_area,
        vein_open_kernel_size,
    )
    vein_mask = vein_u8.astype(np.float32)

    return np.ascontiguousarray(vein_mask)


def preprocess_nir(nir: np.ndarray, segmentation_mask: np.ndarray, clahe_clip_limit: int = 2, clahe_grid_size: int = 11,
                   first_gauss_kernel_size: int = 13, first_gauss_std: float = 5, second_gauss_kernel_size: int = 5,
                   second_gauss_std: int = 5, morph_close_kernel_size: int = 5, hair_dilation_iters: int = 1,
                   hair_mask_kernel_size: int = 3, hair_mask_threshold: float = 0.2) -> (np.ndarray, np.ndarray):
    """
    Preprocess a near-infrared (NIR) image to improve contrast and reduce noise (i.e., hair artifacts).

    The pipeline performs (in order):

    * Cropping input image to ROI
    * Morphological closing (small component removal)
    * Smoothing with Gaussian blur (first time)
    * Sharpening with 2D convolution filter
    * Hair detection and inpainting with a hair mask derived via Meijering filter
    * Contrast enhancement using CLAHE
    * Smoothing with Gaussian blur (second time)

    :param nir: Input NIR image (grayscale).
    :type nir: numpy.ndarray

    :param segmentation_mask: Mask defining the region of interest in range (0,255).
    :type segmentation_mask: numpy.ndarray

    :param clahe_clip_limit: Clip limit for CLAHE contrast enhancement.
    :type clahe_clip_limit: int, optional

    :param clahe_grid_size: Tile grid size for CLAHE contrast enhancement.
    :type clahe_grid_size: int, optional

    :param first_gauss_kernel_size: Kernel size for the initial Gaussian blur.
    :type first_gauss_kernel_size: int, optional

    :param first_gauss_std: Standard deviation for the initial Gaussian blur.
    :type first_gauss_std: float, optional

    :param second_gauss_kernel_size: Kernel size for the second Gaussian blur.
    :type second_gauss_kernel_size: int, optional

    :param second_gauss_std: Standard deviation for the second Gaussian blur.
    :type second_gauss_std: int, optional

    :param morph_close_kernel_size: Kernel size for morphological closing.
    :type morph_close_kernel_size: int, optional

    :param hair_dilation_iters: Number of dilation iterations applied to the hair mask.
    :type hair_dilation_iters: int, optional

    :param hair_mask_kernel_size: Kernel size used for hair mask dilation.
    :type hair_mask_kernel_size: int, optional

    :param hair_mask_threshold: Threshold used to identify hair-like structures.
    :type hair_mask_threshold: float, optional

    :returns: Tuple containing:
              - Preprocessed NIR image with enhanced contrast and reduced noise
              - Binary hair mask indicating detected hair regions
    :rtype: tuple(numpy.ndarray, numpy.ndarray)
    """

    # drop all values outside of ROI (segmentation_mask)
    cropped_nir = apply_mask(nir, segmentation_mask)

    cv2.imwrite('../save_dir/marco_pipeline_outputs/2_cropped_image.png', cropped_nir)

    # raw image fed into a meijering filter yields a mask that marks dark hair, but not veins, which can be used
    # to reduce hair-induced noise
    hair_mask = generate_hair_mask(cropped_nir, hair_mask_threshold, hair_dilation_iters, hair_mask_kernel_size)

    # main pre-processing steps: morphological closing, gaussian blur, sharpening (with 2d convolution),
    # inpainting hair (apply hair mask and refill deleted pixels), clahe (contrast increase), gaussian blur
    processed_nir = cropped_nir
    processed_nir = apply_morph_close(processed_nir, morph_close_kernel_size)
    cv2.imwrite('../save_dir/marco_pipeline_outputs/4_morph_close.png', processed_nir)
    processed_nir = apply_gauss(processed_nir, first_gauss_kernel_size, first_gauss_std)
    cv2.imwrite('../save_dir/marco_pipeline_outputs/5_gauss1.png', processed_nir)
    processed_nir = apply_2dfilter(processed_nir)
    cv2.imwrite('../save_dir/marco_pipeline_outputs/6_sharpening.png', processed_nir)
    processed_nir = inpaint_hair(processed_nir, hair_mask)
    cv2.imwrite('../save_dir/marco_pipeline_outputs/7_inpaint_hair.png', processed_nir)
    processed_nir = apply_clahe(processed_nir, clahe_clip_limit, clahe_grid_size)
    cv2.imwrite('../save_dir/marco_pipeline_outputs/8_clahe.png', processed_nir)
    processed_nir = apply_gauss(processed_nir, second_gauss_kernel_size, second_gauss_std)

    return np.ascontiguousarray(processed_nir), np.ascontiguousarray(hair_mask)


def refine_binary_vein_mask(
        bin_u8: np.ndarray,
        close_k: int,
        min_component_area: int,
        open_k: int = 0,
) -> np.ndarray:
    """
    Refine a binary vein mask: optional closing and opening, then drop small CCs.

    Order: **closing** (bridge short gaps) → **opening** (remove tiny islands) →
    **area filter** (keep only components with at least ``min_component_area`` pixels).

    :param bin_u8: Input binary vein mask (uint8), where foreground pixels are non-zero.
    :type bin_u8: np.ndarray

    :param close_k: Kernel size used for morphological closing.
    :type close_k: int

    :param min_component_area: Minimum area required to retain connected components.
    :type min_component_area: int

    :param open_k: Kernel size for morphological opening (``0`` = skip). Removes small
        pepper noise; use a small odd size (e.g. 3) to avoid eating thin veins.
    :type open_k: int, optional

    :returns: Refined binary vein mask with cleaner and more continuous structures.
    :rtype: np.ndarray
    """

    out = bin_u8
    if close_k >= 3:
        k = close_k | 1
        ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, ell, iterations=1)
    if open_k >= 3:
        k = open_k | 1
        ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, ell, iterations=1)
    if min_component_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        cleaned = np.zeros_like(out)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_component_area:
                cleaned[labels == i] = 1
        out = cleaned
    return out


def inpaint_hair(nir: np.ndarray, hair_mask: np.ndarray) -> np.ndarray:
    """
    Replace hair pixels with inpainted skin-like values so CLAHE tiles are not driven by hair contrast.
    hair_mask: same H×W as nir; >0.5 marks hair (already limited to hand / ROI if caller applies that).

    :param nir: Input NIR image (grayscale).
    :type nir: np.ndarray

    :param hair_mask: Binary mask indicating hair regions to be inpainted,
                      where non-zero values correspond to hair pixels.
    :type hair_mask: np.ndarray

    :returns: NIR image with hair artifacts removed via inpainting.
    :rtype: np.ndarray
    """

    hair_mask = np.clip(hair_mask * 255, 0, 255).astype(np.uint8)

    if int(hair_mask.max()) == 0:
        return nir

    return cv2.inpaint(nir, hair_mask, 3, cv2.INPAINT_TELEA)


def generate_hair_mask(nir: np.ndarray, threshold: float = 0.2, dilate_iters: int = 1, kernel_size=3) -> np.ndarray:
    """
    Generates binary hair mask from unprocessed NIR image using Meijering filter.
    This mask marks dark appearing hair but does not recognize the brighter appearing veins.

    :param nir: Input NIR image (grayscale).
    :type nir: np.ndarray

    :param threshold: Threshold applied to the filter response to identify hair pixels.
    :type threshold: float, optional

    :param dilate_iters: Number of dilation iterations applied to the hair mask.
    :type dilate_iters: int, optional

    :param kernel_size: Kernel size used for morphological dilation.
    :type kernel_size: int, optional

    :returns: Binary mask indicating hair regions, where non-zero values correspond to hair.
    :rtype: np.ndarray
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
    Applies segmentation mask to NIR image to ignore non-area of interest pixels in future steps.

    :param nir: Input NIR image (grayscale).
    :type nir: np.ndarray

    :param mask: Mask with values 0 and 255 specifying the region of interest.
    :type mask: np.ndarray

    :returns: NIR image with only the masked regions retained; pixels outside the mask are zeroed.
    :rtype: np.ndarray
    """

    nir_x = nir.shape[1]
    nir_y = nir.shape[0]
    resized_mask = cv2.resize(mask, (nir_x, nir_y))
    # Binary 0/255 mask; avoid uint8 multiply overflow (e.g. 200 * 255).
    m = (resized_mask > 127).astype(np.float32)
    return np.clip(nir.astype(np.float32) * m, 0, 255).astype(np.uint8)


def apply_clahe(nir: np.ndarray, clip_limit: int, grid_size: int) -> np.ndarray:
    """
    Applies clahe algorithm for contrast enhancement to NIR image.

    :param nir: Input NIR image (grayscale).
    :type nir: np.ndarray

    :param clip_limit: Threshold for contrast limiting.
    :type clip_limit: int

    :param grid_size: Size of the grid for dividing the image into tiles.
    :type grid_size: int

    :returns: Contrast-enhanced NIR image.
    :rtype: np.ndarray
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    clahe_img = np.clip(clahe.apply(nir), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(clahe_img)


def apply_gauss(nir: np.ndarray, kernel_size: int, std: float) -> np.ndarray:
    """
    Applies Gaussian blur to NIR image.

    :param nir: Input NIR image (grayscale).
    :type nir: np.ndarray

    :param kernel_size: Size of the Gaussian kernel (should be odd).
    :type kernel_size: int

    :param std: Standard deviation of the Gaussian kernel.
    :type std: float

    :returns: Smoothed NIR image after applying Gaussian blur.
    :rtype: np.ndarray
    """
    gauss_image = cv2.GaussianBlur(nir, (kernel_size, kernel_size), sigmaX=std)
    return np.ascontiguousarray(gauss_image)


def apply_morph_close(nir: np.ndarray, kernel_size: int) -> np.ndarray:
    """
    Applies morphological close to NIR image.

    :param nir: Input NIR image (grayscale).
    :type nir: np.ndarray

    :param kernel_size: Size of the structuring element used for closing.
    :type kernel_size: int

    :returns: NIR image after morphological closing.
    :rtype: np.ndarray
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    morph_close_nir = cv2.morphologyEx(nir, cv2.MORPH_CLOSE, kernel)
    return np.ascontiguousarray(morph_close_nir)


def apply_2dfilter(nir: np.ndarray) -> np.ndarray:
    """
    Applies 2D filter to NIR image to sharpen it.

    :param nir: Input NIR image (grayscale).
    :type nir: np.ndarray

    :returns: Filtered NIR image after applying the 2D convolution.
    :rtype: np.ndarray
    """
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened_image = cv2.filter2D(nir, -1, kernel)
    return sharpened_image


def mask_to_image(mask: np.ndarray) -> np.ndarray:
    """
    transforms a mask ranged 0-1 into a greyscale image ranged 0-255
    """
    image = np.clip(mask * 255, 0, 255).astype(np.uint8)
    return image


if __name__ == '__main__':
    image = np.ascontiguousarray(cv2.imread('../save_dir/cam2/marco_nir.png', cv2.IMREAD_GRAYSCALE))
    background = np.ascontiguousarray(cv2.imread('../save_dir/background/marco_background.png'))
    rgp_image = np.ascontiguousarray(cv2.imread('../save_dir/cam1/marco_rgb.png'))
    segmentation_mask = segment_hand_from_background(np.ascontiguousarray(rgp_image), np.ascontiguousarray(background), 12)
    segmentation_mask = np.ascontiguousarray(segmentation_mask.mask)
    image = process_images(image, segmentation_mask)
    image = mask_to_image(image)

    cv2.imwrite('../save_dir/marco_pipeline_outputs/11_vein_mask.png', image)
    cv2.imwrite('../save_dir/marco_pipeline_outputs/1_segmentation_mask.png', segmentation_mask)

