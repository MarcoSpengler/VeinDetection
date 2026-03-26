"""
Calibration and display mapping configuration.

Crop rectangles match the GUI convention: pixels removed from each side
(left, right, top, bottom) of the full sensor frame. A future homography or
warp can be layered on top without changing segmentation output coordinates
(segmentation stays in full-frame space; mapping applies when projecting).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class CropRect:
    """
    Per-side crop in pixels (same semantics as ``CameraApp._crop1`` / ``_crop2``).

    :ivar left: Pixels removed from the left edge of the frame.
    :vartype left: int

    :ivar right: Pixels removed from the right edge.
    :vartype right: int

    :ivar top: Pixels removed from the top edge.
    :vartype top: int

    :ivar bottom: Pixels removed from the bottom edge.
    :vartype bottom: int
    """

    left: int = 0
    right: int = 0
    top: int = 0
    bottom: int = 0

    @classmethod
    def from_dict(cls, d: Dict[str, int]) -> "CropRect":
        """
        Build a ``CropRect`` from a dict with optional keys ``left``, ``right``, ``top``, ``bottom``.

        :param d: Mapping of crop keys to pixel counts; missing keys default to ``0``.
        :type d: dict

        :returns: A new ``CropRect`` instance.
        :rtype: CropRect
        """
        return cls(
            left=int(d.get("left", 0)),
            right=int(d.get("right", 0)),
            top=int(d.get("top", 0)),
            bottom=int(d.get("bottom", 0)),
        )

    def to_dict(self) -> Dict[str, int]:
        """
        Serialize the crop to a plain dict.

        :returns: ``left``, ``right``, ``top``, and ``bottom`` as integers.
        :rtype: dict
        """
        return {"left": self.left, "right": self.right, "top": self.top, "bottom": self.bottom}


def apply_crop(frame: np.ndarray, crop: CropRect) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Crop a 2D or 3D array like the GUI pixmap crop.

    :param frame: Input image, shape ``(H, W)`` or ``(H, W, C)``.
    :type frame: np.ndarray

    :param crop: Per-edge crop counts.
    :type crop: CropRect

    :returns: The cropped view and ``(left, top, cw, ch)`` — column offset, row offset,
              cropped width, and cropped height actually used (clamped like the GUI).
              If ``frame`` is empty or the effective size would be non-positive, returns
              the original ``frame`` and ``(0, 0, 0, 0)`` or ``(0, 0, w, h)`` as appropriate.
    :rtype: tuple(numpy.ndarray, tuple[int, int, int, int])
    """
    if frame.size == 0:
        return frame, (0, 0, 0, 0)
    h, w = frame.shape[:2]
    left = min(max(0, crop.left), w - 1)
    right = min(max(0, crop.right), w - 1)
    top = min(max(0, crop.top), h - 1)
    bottom = min(max(0, crop.bottom), h - 1)
    cw = w - left - right
    ch = h - top - bottom
    if cw <= 0 or ch <= 0:
        return frame, (0, 0, w, h)
    out = frame[top : top + ch, left : left + cw]
    return out, (left, top, cw, ch)
