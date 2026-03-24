"""NIR preprocessing — implement steps here (CLAHE, masking, etc.)."""

import numpy as np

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
    # TODO: e.g. CLAHE, blur, unsharp, apply mask from RGB, …
    return np.ascontiguousarray(nir)
