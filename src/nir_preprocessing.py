"""NIR preprocessing — implement steps here (CLAHE, masking, etc.)."""

import numpy as np
import cv2

# OpenCV `cv2` uses NumPy arrays as images: dtype uint8, shape (H, W) grayscale
# or (H, W, 3) for color. That is exactly what the camera hands you after crop,
# so you can use `nir` directly with cv2 (CLAHE, GaussianBlur, …). If you use
# cv2.cvtColor, note the GUI path uses RGB order for multi-channel frames.


def preprocess_nir(nir: np.ndarray, clip_limit: int, grid_size: int) -> np.ndarray:
    """
    `nir` is a normal image array (uint8), suitable as input to cv2 functions.

    Return the processed image in the same layout you need for the GUI (e.g. still
    uint8, same shape, or 2D gray if you convert).
    """
    # TODO: e.g. blur, unsharp, apply mask from RGB, …
    #image_resized = cv2.resize(image, (500, 600))
    #image_bw = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    clahe_img = np.clip(clahe.apply(nir), 0, 255).astype(np.uint8)

    return np.ascontiguousarray(nir)
