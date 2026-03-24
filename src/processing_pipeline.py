"""RGB + NIR pipeline — stubs matching the sequence diagram; fill in over time."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def synchronize_spatial(rgb: np.ndarray, nir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align RGB and NIR in one coordinate system (crop / warp)."""
    # TODO
    return rgb, nir


def segment_skin(rgb: np.ndarray) -> Optional[np.ndarray]:
    """Hand/skin mask from RGB (0/255), same H×W as rgb. Later: warp to NIR."""
    # TODO
    return None


def extract_veins(nir: np.ndarray, skin_mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Vein map or enhanced NIR for detection; optional mask in NIR space."""
    # TODO
    _ = skin_mask
    return None


def process_images(rgb: np.ndarray, nir: np.ndarray) -> dict[str, Any]:
    """Main entry: sync → skin → veins (when implemented)."""
    rgb, nir = synchronize_spatial(rgb, nir)
    skin = segment_skin(rgb)
    veins = extract_veins(nir, skin)  # use skin when you have it in NIR coords
    return {
        "rgb": rgb,
        "nir": nir,
        "skin_mask": skin,
        "vein_mask": veins,
    }
