"""
Calibration and display mapping configuration.

Crop rectangles match the GUI convention: pixels removed from each side
(left, right, top, bottom) of the full sensor frame. A future homography or
warp can be layered on top without changing segmentation output coordinates
(segmentation stays in full-frame space; mapping applies when projecting).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class CropRect:
    """Per-side crop in pixels (same semantics as CameraApp._crop1 / _crop2)."""

    left: int = 0
    right: int = 0
    top: int = 0
    bottom: int = 0

    @classmethod
    def from_dict(cls, d: Dict[str, int]) -> "CropRect":
        return cls(
            left=int(d.get("left", 0)),
            right=int(d.get("right", 0)),
            top=int(d.get("top", 0)),
            bottom=int(d.get("bottom", 0)),
        )

    def to_dict(self) -> Dict[str, int]:
        return {"left": self.left, "right": self.right, "top": self.top, "bottom": self.bottom}


@dataclass
class ProjectionMappingConfig:
    """
    Placeholder for projector ↔ camera mapping. Crop is applied first in the GUI;
    later a 3×3 homography can map cropped image space to projector space.
    """

    rgb_crop: CropRect = field(default_factory=CropRect)
    nir_crop: CropRect = field(default_factory=CropRect)
    # Optional 3×3 homography from cropped NIR plane to projector pixels (set when calibrated).
    nir_to_projector_H: Optional[np.ndarray] = None

    @classmethod
    def from_gui_dicts(
        cls,
        rgb_crop: Dict[str, int],
        nir_crop: Dict[str, int],
        nir_to_projector_H: Any = None,
    ) -> "ProjectionMappingConfig":
        H = np.asarray(nir_to_projector_H, dtype=np.float64) if nir_to_projector_H is not None else None
        if H is not None and H.shape != (3, 3):
            raise ValueError("nir_to_projector_H must be 3×3 when provided")
        return cls(
            rgb_crop=CropRect.from_dict(rgb_crop),
            nir_crop=CropRect.from_dict(nir_crop),
            nir_to_projector_H=H,
        )


def apply_crop(frame: np.ndarray, crop: CropRect) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Crop a 2D or 3D array like the GUI pixmap crop.

    Returns
    -------
    cropped : ndarray
    applied : (left, top, cw, ch) actually used (clamped like the GUI).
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
