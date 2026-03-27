"""
ChArUco-based overlap calibration: projector ↔ RGB (Cam1) ↔ NIR (Cam2).

Projects a synthetic board at native projector resolution, detects corners in
both camera frames, estimates homographies, then derives axis-aligned crops
with a common aspect ratio that covers the mutual projector ROI.
"""

# TODO: write docstrings

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

import cv2 as cv


@dataclass
class CharucoLayout:
    """OpenCV ChArUco board geometry parameters."""

    squares_x: int = 16
    squares_y: int = 12
    square_length: float = 1.0
    marker_length: float = 0.75
    dictionary_id: int = cv.aruco.DICT_5X5_100


@dataclass
class OverlapCalibrationResult:
    """Computed projector-to-camera overlap calibration outputs."""

    #: Projector framebuffer size ``(width, height)`` used during calibration.
    projector_size: Tuple[int, int]  # (width, height)
    #: Number of corner IDs that were jointly detected in projector/RGB/NIR.
    mutual_corner_count: int
    #: 3x3 homography mapping projector pixel ``(x, y, 1)`` to RGB camera pixel.
    proj_to_rgb_H: np.ndarray
    #: 3x3 homography mapping projector pixel ``(x, y, 1)`` to NIR camera pixel.
    proj_to_nir_H: np.ndarray
    #: Axis-aligned GUI crop dict for RGB full frame.
    crop1: Dict[str, int]
    #: Axis-aligned GUI crop dict for NIR full frame.
    crop2: Dict[str, int]
    #: Projector ROI ``(x, y, w, h)`` used as common overlap area.
    proj_roi_xywh: Tuple[int, int, int, int]
    #: RMS reprojection error (pixels) for projector->RGB homography.
    reproj_rms_rgb: float
    #: RMS reprojection error (pixels) for projector->NIR homography.
    reproj_rms_nir: float


def _make_board(layout: CharucoLayout) -> Tuple[cv.aruco.CharucoBoard, cv.aruco.Dictionary]:
    dictionary = cv.aruco.getPredefinedDictionary(layout.dictionary_id)
    board = cv.aruco.CharucoBoard(
        (layout.squares_x, layout.squares_y),
        layout.square_length,
        layout.marker_length,
        dictionary,
    )
    return board, dictionary


def build_charuco_board_image(
    projector_width: int,
    projector_height: int,
    layout: Optional[CharucoLayout] = None,
) -> Tuple[np.ndarray, cv.aruco.CharucoBoard, cv.aruco.Dictionary]:
    """
    Render a ChArUco pattern sized exactly to the projector framebuffer (BGR).

    OpenCV `generateImage` expects outSize = (width, height).
    """
    layout = layout or CharucoLayout()
    board, dictionary = _make_board(layout)
    # marginSize=0, borderBits=1 — fill the canvas; small border helps detection.
    img = board.generateImage(
        (int(projector_width), int(projector_height)),
        marginSize=0,
        borderBits=1,
    )
    if img.ndim == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    return img, board, dictionary


def _gray_u8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    # Prefer caller passing gray; if 3-channel, assume BGR (OpenCV) unless small heuristic fails
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY)


def _normalize_charuco_output(
    charuco_corners,
    charuco_ids,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Ensure corners Nx1x2 float32, ids (N,1) int32 — matches legacy OpenCV layout."""
    if charuco_corners is None or charuco_ids is None:
        return None, None
    cc = np.asarray(charuco_corners, dtype=np.float32)
    ci = np.asarray(charuco_ids, dtype=np.int32)
    if cc.size == 0 or ci.size == 0 or len(cc) < 4:
        return None, None
    if cc.ndim == 3 and cc.shape[1] == 1:
        pass
    elif cc.ndim == 2 and cc.shape[1] == 2:
        cc = cc.reshape(-1, 1, 2)
    elif cc.ndim == 3:
        cc = cc.reshape(-1, 1, 2)
    else:
        return None, None
    if ci.ndim == 1:
        ci = ci.reshape(-1, 1)
    return cc, ci


def _detect_charuco(
    gray: np.ndarray,
    board: cv.aruco.CharucoBoard,
    dictionary: cv.aruco.Dictionary,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return (charucoCorners Nx1x2 float32, charucoIds Nx1 int) or (None, None)."""
    if gray.size == 0:
        return None, None
    gray = _gray_u8(gray)

    charuco_corners = None
    charuco_ids = None

    # OpenCV 4.7+: CharucoDetector (recommended)
    if hasattr(cv.aruco, "CharucoDetector"):
        try:
            ch_det = cv.aruco.CharucoDetector(board)
            det_out = ch_det.detectBoard(gray)
            if det_out is not None and len(det_out) >= 2:
                charuco_corners, charuco_ids = det_out[0], det_out[1]
        except Exception:
            charuco_corners, charuco_ids = None, None

    # Legacy: detectMarkers + interpolateCornersCharuco
    if charuco_corners is None and hasattr(cv.aruco, "detectMarkers"):
        corners, ids, _rej = cv.aruco.detectMarkers(gray, dictionary)
        if ids is not None and len(corners) > 0 and hasattr(cv.aruco, "interpolateCornersCharuco"):
            ret, charuco_corners, charuco_ids = cv.aruco.interpolateCornersCharuco(
                corners, ids, gray, board
            )
            if not ret:
                charuco_corners, charuco_ids = None, None

    # OpenCV 4.7+ without module-level detectMarkers: ArucoDetector + interpolateCornersCharuco
    if charuco_corners is None and hasattr(cv.aruco, "ArucoDetector"):
        ar_det = cv.aruco.ArucoDetector(dictionary, cv.aruco.DetectorParameters())
        corners, ids, _rej = ar_det.detectMarkers(gray)
        if ids is not None and len(corners) > 0 and hasattr(cv.aruco, "interpolateCornersCharuco"):
            ret, charuco_corners, charuco_ids = cv.aruco.interpolateCornersCharuco(
                corners, ids, gray, board
            )
            if not ret:
                charuco_corners, charuco_ids = None, None

    return _normalize_charuco_output(charuco_corners, charuco_ids)


def build_projector_corner_map(
    board_bgr: np.ndarray,
    board: cv.aruco.CharucoBoard,
    dictionary: cv.aruco.Dictionary,
) -> Dict[int, np.ndarray]:
    """
    For each detected ChArUco corner on the synthetic full-screen board, map
    corner id → (u, v) in projector / pattern pixel coordinates.
    """
    gray = cv.cvtColor(board_bgr, cv.COLOR_BGR2GRAY)
    cc, ci = _detect_charuco(gray, board, dictionary)
    if cc is None or ci is None:
        return {}
    out: Dict[int, np.ndarray] = {}
    for i in range(len(ci)):
        cid = int(ci[i, 0])
        out[cid] = cc[i, 0, :].astype(np.float64)
    return out


def _rms_reproj(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> float:
    """src, dst: (N,2)."""
    if src.shape[0] == 0:
        return 0.0
    ones = np.ones((src.shape[0], 1), dtype=np.float64)
    hom = np.hstack([src, ones])
    pred = (H @ hom.T).T
    pred = pred[:, :2] / pred[:, 2:3]
    err = np.linalg.norm(pred - dst, axis=1)
    return float(np.sqrt(np.mean(err**2)))


def _bbox_aspect_expand(x0: float, y0: float, x1: float, y1: float, aspect_wh: float):
    """Expand integer bbox (x0,y0)-(x1,y1) to match width/height == aspect_wh."""
    w = x1 - x0
    h = y1 - y0
    if w <= 0 or h <= 0:
        return int(x0), int(y0), int(x1), int(y1)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cur = w / h
    if cur > aspect_wh:
        # too wide → grow height
        h = w / aspect_wh
    else:
        # too tall → grow width
        w = h * aspect_wh
    nx0 = cx - w / 2.0
    ny0 = cy - h / 2.0
    nx1 = cx + w / 2.0
    ny1 = cy + h / 2.0
    return int(round(nx0)), int(round(ny0)), int(round(nx1)), int(round(ny1))


def _quad_axis_aligned_crop(
    quad_xy: np.ndarray,
    frame_w: int,
    frame_h: int,
    aspect_wh: float,
) -> Dict[str, int]:
    """
    quad_xy: (4,2) corners in pixel coords. Returns GUI crop dict
    left, right, top, bottom (pixels stripped from each side).
    """
    xmin = float(np.clip(np.min(quad_xy[:, 0]), 0, frame_w - 1))
    xmax = float(np.clip(np.max(quad_xy[:, 0]), 0, frame_w - 1))
    ymin = float(np.clip(np.min(quad_xy[:, 1]), 0, frame_h - 1))
    ymax = float(np.clip(np.max(quad_xy[:, 1]), 0, frame_h - 1))
    if xmax <= xmin or ymax <= ymin:
        return {"left": 0, "right": 0, "top": 0, "bottom": 0}

    x0, y0, x1, y1 = _bbox_aspect_expand(xmin, ymin, xmax, ymax, aspect_wh)
    # Clamp bbox to image
    x0 = max(0, min(x0, frame_w - 1))
    y0 = max(0, min(y0, frame_h - 1))
    x1 = max(x0 + 1, min(x1, frame_w))
    y1 = max(y0 + 1, min(y1, frame_h))
    # Re-expand inside image if clamp broke aspect (shrink to fit)
    w = x1 - x0
    h = y1 - y0
    if w / h > aspect_wh + 1e-6:
        # too wide, reduce w
        w = int(round(h * aspect_wh))
        w = min(w, x1 - x0)
        cx = (x0 + x1) // 2
        x0 = max(0, cx - w // 2)
        x1 = min(frame_w, x0 + w)
        x0 = x1 - w
    elif w / h + 1e-6 < aspect_wh:
        h = int(round(w / aspect_wh))
        h = min(h, y1 - y0)
        cy = (y0 + y1) // 2
        y0 = max(0, cy - h // 2)
        y1 = min(frame_h, y0 + h)
        y0 = y1 - h

    left = int(x0)
    top = int(y0)
    cw = int(x1 - x0)
    ch = int(y1 - y0)
    right = int(frame_w - left - cw)
    bottom = int(frame_h - top - ch)
    left = max(0, left)
    right = max(0, right)
    top = max(0, top)
    bottom = max(0, bottom)
    return {"left": left, "right": right, "top": top, "bottom": bottom}


def compute_overlap_calibration(
    rgb_frame: np.ndarray,
    nir_frame: np.ndarray,
    projector_width: int,
    projector_height: int,
    layout: Optional[CharucoLayout] = None,
    margin_px: int = 8,
) -> OverlapCalibrationResult:
    """
    Use the same board definition as shown on the projector (native WxH).

    Frames must be the uncropped full-sensor images as used elsewhere in the app
    (already rotated if the worker applies rotate_180).
    """
    layout = layout or CharucoLayout()
    board_bgr, board, dictionary = build_charuco_board_image(
        projector_width, projector_height, layout
    )
    proj_map = build_projector_corner_map(board_bgr, board, dictionary)
    if len(proj_map) < 6:
        raise RuntimeError(
            f"Konnte das synthetische Muster nicht auswerten ({len(proj_map)} Ecken)."
        )

    if rgb_frame.ndim == 3:
        rgb_g = cv.cvtColor(rgb_frame, cv.COLOR_RGB2GRAY)
    else:
        rgb_g = rgb_frame
    if nir_frame.ndim == 3:
        nir_g = cv.cvtColor(nir_frame, cv.COLOR_RGB2GRAY)
    else:
        nir_g = nir_frame

    cc_r, ci_r = _detect_charuco(rgb_g, board, dictionary)
    cc_n, ci_n = _detect_charuco(nir_g, board, dictionary)
    if cc_r is None or cc_n is None:
        raise RuntimeError(
            "Kalibrierung nicht möglich. Bitte sicherstellen, dass sich das Kalibrierobjekt "
            "vollständig im Bild befindet."
        )

    ids_r = {int(ci_r[i, 0]) for i in range(len(ci_r))}
    ids_n = {int(ci_n[i, 0]) for i in range(len(ci_n))}
    ids_p = set(proj_map.keys())
    mutual = sorted(ids_r & ids_n & ids_p)
    if len(mutual) < 6:
        raise RuntimeError(
            "Kalibrierung nicht möglich. Bitte sicherstellen, dass sich das Kalibrierobjekt "
            "vollständig im Bild befindet."
        )

    pts_p = np.stack([proj_map[i] for i in mutual], axis=0)
    pts_r = np.stack(
        [cc_r[np.where(ci_r[:, 0] == i)[0][0], 0, :] for i in mutual],
        axis=0,
    ).astype(np.float64)
    pts_n = np.stack(
        [cc_n[np.where(ci_n[:, 0] == i)[0][0], 0, :] for i in mutual],
        axis=0,
    ).astype(np.float64)

    H_pr, _ = cv.findHomography(pts_p, pts_r, cv.RANSAC, 3.0)
    H_pn, _ = cv.findHomography(pts_p, pts_n, cv.RANSAC, 3.0)
    if H_pr is None or H_pn is None:
        raise RuntimeError("Homographie-Schätzung fehlgeschlagen.")

    rms_r = _rms_reproj(H_pr, pts_p, pts_r)
    rms_n = _rms_reproj(H_pn, pts_p, pts_n)

    px0 = float(np.min(pts_p[:, 0])) - margin_px
    py0 = float(np.min(pts_p[:, 1])) - margin_px
    px1 = float(np.max(pts_p[:, 0])) + margin_px
    py1 = float(np.max(pts_p[:, 1])) + margin_px
    px0 = max(0.0, px0)
    py0 = max(0.0, py0)
    px1 = min(float(projector_width - 1), px1)
    py1 = min(float(projector_height - 1), py1)

    aspect = (px1 - px0) / max(py1 - py0, 1e-6)
    rx0, ry0, rx1, ry1 = _bbox_aspect_expand(px0, py0, px1, py1, aspect)
    rx0 = max(0, min(rx0, projector_width - 2))
    ry0 = max(0, min(ry0, projector_height - 2))
    rx1 = max(rx0 + 2, min(rx1, projector_width))
    ry1 = max(ry0 + 2, min(ry1, projector_height))
    roi_w = rx1 - rx0
    roi_h = ry1 - ry0
    aspect_final = roi_w / max(roi_h, 1)

    rect_p = np.array(
        [[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]],
        dtype=np.float64,
    ).reshape(-1, 1, 2)
    quad_r = cv.perspectiveTransform(rect_p, H_pr).reshape(4, 2)
    quad_n = cv.perspectiveTransform(rect_p, H_pn).reshape(4, 2)

    rh, rw = rgb_frame.shape[:2]
    nh, nw = nir_frame.shape[:2]
    crop1 = _quad_axis_aligned_crop(quad_r, rw, rh, aspect_final)
    crop2 = _quad_axis_aligned_crop(quad_n, nw, nh, aspect_final)

    return OverlapCalibrationResult(
        projector_size=(int(projector_width), int(projector_height)),
        mutual_corner_count=len(mutual),
        proj_to_rgb_H=H_pr.astype(np.float64),
        proj_to_nir_H=H_pn.astype(np.float64),
        crop1=crop1,
        crop2=crop2,
        proj_roi_xywh=(int(rx0), int(ry0), int(roi_w), int(roi_h)),
        reproj_rms_rgb=rms_r,
        reproj_rms_nir=rms_n,
    )


def homography_to_list(H: np.ndarray) -> List[List[float]]:
    """Convert a 3x3 homography matrix to nested Python float lists."""
    return H.reshape(3, 3).astype(float).tolist()
