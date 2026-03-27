"""Load and save the camera GUI configuration from a JSON file.

The settings file lives at the project root (next to ``src/``), default name
``camera_gui.json``. Values are merged into :data:`DEFAULT_GUI_CONFIG` so new
keys added in code still get defaults when absent from the file.

.. seealso::

   The camera app reads this dict for crop rectangles, NIR processing
   parameters, camera exposure, overlap homographies, and window geometry.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Path to the JSON file used by :func:`load_gui_config` / :func:`save_gui_config`.
CONFIG_PATH = _PROJECT_ROOT / "camera_gui.json"

#: Default GUI settings used when the file is missing or keys are omitted.
#: Nested dicts (e.g. ``cam1``, ``crop1``) are merged recursively; unknown keys
#: in the file are ignored.
DEFAULT_GUI_CONFIG = {
    "crop1": {"left": 0, "right": 649, "top": 175, "bottom": 195},
    "crop2": {"left": 475, "right": 194, "top": 649, "bottom": 481},
    "record_format": "PNG",
    "hand_overlay": True,
    "bg_diff_threshold": 15,
    "projector_left_margin_px": 254,
    "projector_screen_index": 1,
    "nir_clip_limit": 10,
    "nir_grid": 4,
    "nir_gauss": 13,
    "nir_second_gauss": 5,
    "nir_second_gauss_std": 5.0,
    "nir_frangi_sigma_min": 4,
    "nir_frangi_sigma_max": 4,
    "nir_meijering_sigma_1": 1,
    "nir_meijering_sigma_2": 2,
    "nir_sato_sigma_1": 1,
    "nir_sato_sigma_2": 2,
    "nir_scale_step": 1.0,
    "nir_filter_alpha": 1.0,
    "nir_filter_beta": 1.0,
    "nir_filter_gamma": 0.8,
    "nir_vein_threshold": 0.015,
    "nir_hair_threshold": 0.2,
    # Nach Venen-Schwelle: Closing (0=aus) und Mindestfläche pro BLOB in px (0=aus).
    "nir_vein_bin_close": 0,
    "nir_vein_open": 0,
    "nir_vein_min_area": 0,
    "nir_gauss_std": 5.0,
    "nir_morph_close": 5,
    # 0 Frangi, 1 Meijering, 2 Sato, 3 F×M×S, 4 M×S — passed to process_images(mask_type=…)
    "nir_mask_type": 0,
    "show_crop_panel": False,
    "window_geometry": None,
    "cam1": {
        "fps": 10,
        "exp_time": 8000,
        "gain": [1.0, 0],
        "rotate_180": True,
    },
    "cam2": {
        "fps": 5,
        "exp_time": 10000,
        "gain": [1.0, 0],
        "rotate_180": True,
    },
    # Last ChArUco overlap solve: projector→camera homographies (3×3), or null.
    "overlap_homographies": None,
    # Optional runtime NIR undistortion before projector warp.
    # NOTE: Requires a matching undistorted homography key in overlap_homographies
    # (proj_to_nir_undistorted), otherwise runtime falls back to normal behavior.
    "nir_runtime_undistort_enabled": False,
    "nir_runtime_camera_matrix": None,
    "nir_runtime_dist_coeffs": None,
}


def config_file_path() -> str:
    """Return the absolute path to the GUI config JSON file as a string.

    :returns: Path to ``camera_gui.json`` under the project root.
    :rtype: str
    """
    return str(CONFIG_PATH)


def _merge(base: dict, patch: dict) -> None:
    """Recursively overlay ``patch`` onto ``base`` for keys that exist in ``base``."""
    for k, v in patch.items():
        if k not in base:
            continue
        if isinstance(base[k], dict) and isinstance(v, dict):
            _merge(base[k], v)
        else:
            base[k] = v


def load_gui_config() -> dict:
    """Load GUI settings from disk, merged with :data:`DEFAULT_GUI_CONFIG`.

    If the file is missing, returns a deep copy of the defaults. If the file
    is invalid JSON or unreadable, prints a short message and still returns
    defaults (possibly partially merged if parsing started).

    Migrates legacy ``nir_mask_overlay`` string values to ``nir_mask_type``
    integers when ``nir_mask_type`` is absent.

    :returns: Configuration dict for the camera GUI.
    :rtype: dict
    """
    c = deepcopy(DEFAULT_GUI_CONFIG)
    if not CONFIG_PATH.is_file():
        return c
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            _merge(c, data)
            # Legacy string key → int mask_type (older camera_gui.json)
            if "nir_mask_type" not in data and "nir_mask_overlay" in data:
                legacy = data["nir_mask_overlay"]
                if isinstance(legacy, str):
                    c["nir_mask_type"] = {
                        "frangi": 0,
                        "meijering": 1,
                        "sato": 2,
                        "fms": 3,
                        "ms": 4,
                    }.get(legacy, 0)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[GUI config] load failed: {e}")
    return c


def save_gui_config(c: dict) -> bool:
    """Write the given configuration dict to :data:`CONFIG_PATH` as JSON.

    :param c: Full or partial settings to persist (typically the in-memory GUI state).
    :type c: dict

    :returns: ``True`` on success; ``False`` if writing fails (error is printed).
    :rtype: bool
    """
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=2)
            f.write("\n")
        return True
    except (OSError, TypeError, ValueError) as e:
        print(f"[GUI config] save failed ({CONFIG_PATH}): {e}")
        return False
