"""
Load and save the camera GUI configuration from a JSON file.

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
#: Common typo / legacy name — used only if :data:`CONFIG_PATH` is missing.
CONFIG_PATH_TYPO = _PROJECT_ROOT / "camera_guy.json"

# TODO: remove deprecated config parameters (e.g Sato)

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
"""
Default GUI settings used when the file is missing or keys are omitted.
Nested dicts (e.g. cam1, crop1) are merged recursively; unknown keys in the file are ignored.

:type DEFAULT_GUI_CONFIG: dict[str, Any]

:keys:

    **General Settings**

    - **crop1** (*dict[str, int]*):
      Region of interest for first crop with keys ``left``, ``right``, ``top``, ``bottom``.

    - **crop2** (*dict[str, int]*):
      Region of interest for second crop with keys ``left``, ``right``, ``top``, ``bottom``.

    - **record_format** (*str*):
      Image recording format (e.g., ``"PNG"``).

    - **hand_overlay** (*bool*):
      Whether to overlay detected hand in the output.

    - **bg_diff_threshold** (*int*):
      Threshold used for background subtraction.

    - **projector_left_margin_px** (*int*):
      Left margin offset for projector in pixels.

    - **projector_screen_index** (*int*):
      Index of the screen used for projection.

    **NIR Processing**

    - **nir_clip_limit** (*int*):
      CLAHE clip limit.

    - **nir_grid** (*int*):
      CLAHE grid size.

    - **nir_gauss** (*int*):
      Kernel size for initial Gaussian blur (odd integer).

    - **nir_gauss_std** (*float*):
      Standard deviation for initial Gaussian blur.

    - **nir_second_gauss** (*int*):
      Kernel size for secondary Gaussian blur (odd integer).

    - **nir_second_gauss_std** (*float*):
      Standard deviation for secondary Gaussian blur.

    - **nir_frangi_sigma_min** (*int*):
      Minimum sigma for Frangi filter.

    - **nir_frangi_sigma_max** (*int*):
      Maximum sigma for Frangi filter.

    - **nir_filter_alpha** (*float*):
      Alpha parameter for Frangi filter.

    - **nir_filter_beta** (*float*):
      Beta parameter for Frangi filter.

    - **nir_filter_gamma** (*float*):
      Gamma parameter for Frangi filter.

    - **nir_vein_threshold** (*float*):
      Threshold for vein detection.

    - **nir_hair_threshold** (*float*):
      Threshold for hair detection.

    **Morphological Post-processing**

    - **nir_vein_bin_close** (*int*):
      Closing kernel size after vein thresholding (``0`` disables).

    - **nir_vein_open** (*int*):
      Opening kernel size after vein thresholding (``0`` disables).

    - **nir_vein_min_area** (*int*):
      Minimum blob area in pixels (``0`` disables filtering).

    - **nir_morph_close** (*int*):
      Kernel size for general morphological closing.

    **GUI**

    - **show_crop_panel** (*bool*):
      Whether to display crop configuration panel.

    - **window_geometry** (*str | None*):
      Serialized window geometry.

    **Camera Configuration**

    - **cam1** (*dict[str, Any]*):
      Camera 1 configuration:

      - ``fps`` (*int*): Frames per second.
      - ``exp_time`` (*int*): Exposure time in microseconds.
      - ``gain`` (*list[float, int]*): Gain values.
      - ``rotate_180`` (*bool*): Rotate image by 180°.

    - **cam2** (*dict[str, Any]*):
      Camera 2 configuration (same structure as ``cam1``).

    **Calibration**

    - **overlap_homographies** (*dict[str, array-like] | None*):
      3×3 homography matrices mapping projector to camera coordinates.

    **Runtime NIR Undistortion**

    - **nir_runtime_undistort_enabled** (*bool*):
      Enable runtime undistortion before projector warp.

    - **nir_runtime_camera_matrix** (*array-like | None*):
      Camera intrinsic matrix.

    - **nir_runtime_dist_coeffs** (*array-like | None*):
      Distortion coefficients.

:notes:

    - Pixel-based parameters are in integer units unless specified otherwise.
    - Gaussian kernel sizes should be odd integers.
    - Runtime undistortion requires a matching homography key
    - Optional runtime NIR undistortion before projector warp requires a matching undistorted homography key in
        `overlap_homographies` (`proj_to_nir_undistorted`), otherwise runtime falls back to normal behavior.
"""


def config_file_path() -> str:
    """Return the absolute path to the GUI config JSON file as a string.

    :returns: Path to ``camera_gui.json`` under the project root.
    :rtype: str
    """
    return str(CONFIG_PATH)


def _merge(base: dict, patch: dict) -> None:
    """
    Recursively overlay ``patch`` onto ``base`` for keys that exist in ``base``.

    JSON ``null`` is skipped so defaults are not replaced with Python ``None`` (which
    would crash consumers expecting e.g. ``int`` or ``.items()`` on crops).

    :param base: Dictionary of keys to ``patch`` onto.
    :type base: dict
    :param patch: Dictionary of keys to overlay onto ``base``.
    :type patch: dict
    """
    for k, v in patch.items():
        if k not in base:
            continue
        if v is None:
            continue
        if isinstance(base[k], dict) and isinstance(v, dict):
            _merge(base[k], v)
        elif isinstance(base[k], dict) and not isinstance(v, dict):
            continue
        else:
            base[k] = v


_SANITIZE_SKIP_KEYS = frozenset(
    {"crop1", "crop2", "cam1", "cam2", "overlap_homographies", "record_format"}
)


def _sanitize_crops_from_defaults(c: dict, d: dict) -> None:
    for name in ("crop1", "crop2"):
        sub = c.get(name)
        if not isinstance(sub, dict):
            c[name] = deepcopy(d[name])
            continue
        for side in ("left", "right", "top", "bottom"):
            raw = sub.get(side, d[name][side])
            try:
                sub[side] = int(raw)
            except (TypeError, ValueError):
                sub[side] = int(d[name][side])


def _sanitize_cam_blocks_from_defaults(c: dict, d: dict) -> None:
    for name in ("cam1", "cam2"):
        sub = c.get(name)
        if not isinstance(sub, dict):
            c[name] = deepcopy(d[name])
            continue
        for ck, dv in d[name].items():
            if ck not in sub or sub[ck] is None:
                sub[ck] = deepcopy(dv) if isinstance(dv, (dict, list)) else dv


def _sanitize_overlap_homographies(c: dict) -> None:
    ov = c.get("overlap_homographies")
    if ov is not None and not isinstance(ov, dict):
        c["overlap_homographies"] = None


def _sanitize_record_format(c: dict, d: dict) -> None:
    rf = c.get("record_format")
    if not isinstance(rf, str) or not rf.strip():
        c["record_format"] = d["record_format"]
    else:
        c["record_format"] = rf.strip()


def _coerce_scalar_from_default(c: dict, k: str, dv) -> None:
    # bool before int: bool is a subclass of int in Python.
    if isinstance(dv, bool):
        c[k] = bool(c.get(k, dv))
    elif isinstance(dv, int):
        try:
            c[k] = int(c.get(k, dv))
        except (TypeError, ValueError):
            c[k] = dv
    elif isinstance(dv, float):
        try:
            c[k] = float(c.get(k, dv))
        except (TypeError, ValueError):
            c[k] = dv


def _sanitize_scalar_keys_from_defaults(c: dict, d: dict) -> None:
    for k, dv in d.items():
        if k in _SANITIZE_SKIP_KEYS:
            continue
        _coerce_scalar_from_default(c, k, dv)


def _sanitize_gui_config(c: dict) -> None:
    """
    Ensure merged config matches expected shapes so :class:`camera_app.CameraApp`
    cannot crash on ``int(...)``, ``.items()``, or deep copies of camera blocks.

    Mutates ``c`` in place.
    """
    d = DEFAULT_GUI_CONFIG
    _sanitize_crops_from_defaults(c, d)
    _sanitize_cam_blocks_from_defaults(c, d)
    _sanitize_overlap_homographies(c)
    _sanitize_record_format(c, d)
    _sanitize_scalar_keys_from_defaults(c, d)


def _config_file_to_read() -> Path | None:
    """
    Prefer ``camera_gui.json``; if missing, allow ``camera_guy.json`` (common typo).
    """
    if CONFIG_PATH.is_file():
        return CONFIG_PATH
    if CONFIG_PATH_TYPO.is_file():
        return CONFIG_PATH_TYPO
    return None


def load_gui_config() -> dict:
    """
    Load GUI settings from disk, merged with :py:data:`DEFAULT_GUI_CONFIG`.

    If the file is missing, returns a deep copy of the defaults. If the file
    is invalid JSON or unreadable, prints a short message and still returns
    defaults (possibly partially merged if parsing started).

    Migrates legacy ``nir_mask_overlay`` string values to ``nir_mask_type``
    integers when ``nir_mask_type`` is absent.

    :returns: Configuration dict for the camera GUI.
    :rtype: dict
    """
    c = deepcopy(DEFAULT_GUI_CONFIG)
    path = _config_file_to_read()
    if path is None:
        return c
    try:
        with open(path, encoding="utf-8") as f:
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
        _sanitize_gui_config(c)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[GUI config] load failed ({path}): {e}")
        return deepcopy(DEFAULT_GUI_CONFIG)
    except Exception as e:
        print(f"[GUI config] invalid or incomplete settings ({path}): {e}")
        return deepcopy(DEFAULT_GUI_CONFIG)
    return c


def save_gui_config(c: dict) -> bool:
    """
    Write the given configuration dict to :py:data:`CONFIG_PATH` as JSON.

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
