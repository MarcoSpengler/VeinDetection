"""RGB + NIR pipeline — stubs matching the sequence diagram; fill in over time."""

from __future__ import annotations
from typing import Any, Optional
import numpy as np
import skimage


def extract_veins(nir: np.ndarray) -> Optional[np.ndarray]:
    """Vein map or enhanced NIR for detection; optional mask in NIR space."""
    # TODO
    return None


def process_images(rgb: np.ndarray, nir: np.ndarray) -> dict[str, Any]:
    """Main entry: sync → skin → veins (when implemented)."""
    veins = extract_veins(nir)  # use skin when you have it in NIR coords
    return {
        "rgb": rgb,
        "nir": nir,
        "vein_mask": veins,
    }
