"""GUI defaults in ~/.config/vein-segmentation/camera_gui.json (or $XDG_CONFIG_HOME)."""

import json
import os
from copy import deepcopy
from pathlib import Path

DEFAULT_GUI_CONFIG = {
    "crop1": {"left": 0, "right": 649, "top": 175, "bottom": 195},
    "crop2": {"left": 475, "right": 194, "top": 649, "bottom": 481},
    "record_format": "Raw",
    "hand_overlay": True,
    "bg_diff_threshold": 15,
    "projector_left_margin_px": 254,
    "projector_screen_index": 1,
    "nir_clip_limit": 4,
    "nir_grid": 11,
    "nir_gauss": 13,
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
}


def _path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    root = Path(xdg) if xdg else Path.home() / ".config"
    return root / "vein-segmentation" / "camera_gui.json"


def config_file_path() -> str:
    """Absolute path to the JSON file (for UI messages)."""
    return str(_path().resolve())


def _merge(base: dict, patch: dict) -> None:
    for k, v in patch.items():
        if k not in base:
            continue
        if isinstance(base[k], dict) and isinstance(v, dict):
            _merge(base[k], v)
        else:
            base[k] = v


def load_gui_config() -> dict:
    c = deepcopy(DEFAULT_GUI_CONFIG)
    p = _path()
    if p.is_file():
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                _merge(c, data)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[GUI config] load failed: {e}")
    return c


def save_gui_config(c: dict) -> bool:
    p = _path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(c, f, indent=2)
            f.write("\n")
        return True
    except (OSError, TypeError, ValueError) as e:
        print(f"[GUI config] save failed ({p}): {e}")
        return False
