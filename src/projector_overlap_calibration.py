"""
ChArUco-based overlap calibration: projector ↔ RGB (Cam1) ↔ NIR (Cam2).

Projects a synthetic board at native projector resolution, detects corners in
both camera frames, estimates homographies, then derives axis-aligned crops
with a common aspect ratio that covers the mutual projector ROI.
"""

# TODO: write docstrings

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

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
class OverlapCalibrationResult:  # pylint: disable=too-many-instance-attributes
    """Computed projector-to-camera overlap calibration outputs."""

    #: Number of corner IDs that were jointly detected in projector/RGB/NIR.
    mutual_corner_count: int
    #: 3x3 homography mapping projector pixel ``(x, y, 1)`` to RGB camera pixel.
    proj_to_rgb_homography: np.ndarray
    #: 3x3 homography mapping projector pixel ``(x, y, 1)`` to NIR camera pixel.
    proj_to_nir_homography: np.ndarray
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


@dataclass
class OverlapCalibrationInputs:
    """Inputs for :func:`compute_overlap_calibration`."""

    rgb_frame: np.ndarray
    nir_frame: np.ndarray
    projector_width: int
    projector_height: int
    layout: Optional[CharucoLayout] = None
    margin_px: int = 8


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


def _charuco_via_charuco_detector(
    gray: np.ndarray,
    board: cv.aruco.CharucoBoard,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if not hasattr(cv.aruco, "CharucoDetector"):
        return None, None
    try:
        ch_det = cv.aruco.CharucoDetector(board)
        det_out = ch_det.detectBoard(gray)
    except Exception:
        return None, None
    if det_out is None or not isinstance(det_out, (tuple, list)) or len(det_out) < 2:
        return None, None
    items = list(det_out)
    return items[0], items[1]


def _aruco_raw_marker_detection(
    gray: np.ndarray,
    dictionary: cv.aruco.Dictionary,
    use_aruco_detector: bool,
) -> Optional[Tuple[Any, Any]]:
    if use_aruco_detector:
        if not hasattr(cv.aruco, "ArucoDetector"):
            return None
        ar_det = cv.aruco.ArucoDetector(dictionary, cv.aruco.DetectorParameters())
        raw = ar_det.detectMarkers(gray)
    else:
        if not hasattr(cv.aruco, "detectMarkers"):
            return None
        raw = cv.aruco.detectMarkers(gray, dictionary)
    if not isinstance(raw, tuple) or len(raw) < 2:
        return None
    return raw[0], raw[1]


def _interpolate_charuco_from_markers(
    gray: np.ndarray,
    board: cv.aruco.CharucoBoard,
    corners: Any,
    ids: Any,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if ids is None or len(corners) == 0 or not hasattr(cv.aruco, "interpolateCornersCharuco"):
        return None, None
    interp = cv.aruco.interpolateCornersCharuco(corners, ids, gray, board)
    if interp is None or not isinstance(interp, (tuple, list)) or len(interp) < 3:
        return None, None
    parts = list(interp)
    if not parts[0]:
        return None, None
    return parts[1], parts[2]


def _charuco_via_detect_markers(
    gray: np.ndarray,
    board: cv.aruco.CharucoBoard,
    dictionary: cv.aruco.Dictionary,
    *,
    use_aruco_detector: bool,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    detected = _aruco_raw_marker_detection(gray, dictionary, use_aruco_detector)
    if detected is None:
        return None, None
    corners, ids = detected
    return _interpolate_charuco_from_markers(gray, board, corners, ids)


def _detect_charuco(
    gray: np.ndarray,
    board: cv.aruco.CharucoBoard,
    dictionary: cv.aruco.Dictionary,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return (charucoCorners Nx1x2 float32, charucoIds Nx1 int) or (None, None)."""
    if gray.size == 0:
        return None, None
    gray = _gray_u8(gray)

    charuco_corners, charuco_ids = _charuco_via_charuco_detector(gray, board)

    if charuco_corners is None:
        charuco_corners, charuco_ids = _charuco_via_detect_markers(
            gray, board, dictionary, use_aruco_detector=False
        )

    if charuco_corners is None:
        charuco_corners, charuco_ids = _charuco_via_detect_markers(
            gray, board, dictionary, use_aruco_detector=True
        )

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


def _rms_reproj(homography: np.ndarray, src: np.ndarray, dst: np.ndarray) -> float:
    """src, dst: (N,2)."""
    if src.shape[0] == 0:
        return 0.0
    ones = np.ones((src.shape[0], 1), dtype=np.float64)
    hom = np.hstack([src, ones])
    pred = (homography @ hom.T).T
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


def _fit_axis_bbox_to_aspect(
    bbox_xyxy: tuple[int, int, int, int],
    frame_wh: tuple[int, int],
    aspect_wh: float,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox_xyxy
    frame_w, frame_h = frame_wh
    w = x1 - x0
    h = y1 - y0
    if w / h > aspect_wh + 1e-6:
        nw = int(round(h * aspect_wh))
        nw = min(nw, x1 - x0)
        cx = (x0 + x1) // 2
        x0 = max(0, cx - nw // 2)
        x1 = min(frame_w, x0 + nw)
        x0 = x1 - nw
    elif w / h + 1e-6 < aspect_wh:
        nh = int(round(w / aspect_wh))
        nh = min(nh, y1 - y0)
        cy = (y0 + y1) // 2
        y0 = max(0, cy - nh // 2)
        y1 = min(frame_h, y0 + nh)
        y0 = y1 - nh
    return x0, y0, x1, y1


def _quad_float_bounds(
    quad_xy: np.ndarray, frame_w: int, frame_h: int
) -> tuple[float, float, float, float]:
    xmin = float(np.clip(np.min(quad_xy[:, 0]), 0, frame_w - 1))
    xmax = float(np.clip(np.max(quad_xy[:, 0]), 0, frame_w - 1))
    ymin = float(np.clip(np.min(quad_xy[:, 1]), 0, frame_h - 1))
    ymax = float(np.clip(np.max(quad_xy[:, 1]), 0, frame_h - 1))
    return xmin, xmax, ymin, ymax


def _crop_dict_from_inner_rect(
    frame_wh: tuple[int, int],
    inner_xyxy: tuple[int, int, int, int],
) -> Dict[str, int]:
    frame_w, frame_h = frame_wh
    bx0, by0, bx1, by1 = inner_xyxy
    left = int(bx0)
    top = int(by0)
    cw = int(bx1 - bx0)
    ch = int(by1 - by0)
    right = int(frame_w - left - cw)
    bottom = int(frame_h - top - ch)
    return {
        "left": max(0, left),
        "right": max(0, right),
        "top": max(0, top),
        "bottom": max(0, bottom),
    }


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
    xmin, xmax, ymin, ymax = _quad_float_bounds(quad_xy, frame_w, frame_h)
    if xmax <= xmin or ymax <= ymin:
        return {"left": 0, "right": 0, "top": 0, "bottom": 0}

    bx0, by0, bx1, by1 = _bbox_aspect_expand(xmin, ymin, xmax, ymax, aspect_wh)
    bx0 = max(0, min(bx0, frame_w - 1))
    by0 = max(0, min(by0, frame_h - 1))
    bx1 = max(bx0 + 1, min(bx1, frame_w))
    by1 = max(by0 + 1, min(by1, frame_h))
    bx0, by0, bx1, by1 = _fit_axis_bbox_to_aspect(
        (bx0, by0, bx1, by1), (frame_w, frame_h), aspect_wh
    )
    return _crop_dict_from_inner_rect((frame_w, frame_h), (bx0, by0, bx1, by1))


def _to_gray_u8_rgb(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        return cv.cvtColor(frame, cv.COLOR_RGB2GRAY)
    return frame


def _mutual_charuco_correspondences(
    proj_map: Dict[int, np.ndarray],
    cc_r: np.ndarray,
    ci_r: np.ndarray,
    cc_n: np.ndarray,
    ci_n: np.ndarray,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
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
    return mutual, pts_p, pts_r, pts_n


def _homographies_and_rms(
    pts_p: np.ndarray,
    pts_r: np.ndarray,
    pts_n: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    homography_proj_rgb, _ = cv.findHomography(pts_p, pts_r, cv.RANSAC, 3.0)
    homography_proj_nir, _ = cv.findHomography(pts_p, pts_n, cv.RANSAC, 3.0)
    if homography_proj_rgb is None or homography_proj_nir is None:
        raise RuntimeError("Homographie-Schätzung fehlgeschlagen.")
    rms_r = _rms_reproj(homography_proj_rgb, pts_p, pts_r)
    rms_n = _rms_reproj(homography_proj_nir, pts_p, pts_n)
    return homography_proj_rgb, homography_proj_nir, rms_r, rms_n


def _projector_points_margin_bbox(
    pts_p: np.ndarray,
    margin_px: int,
    projector_width: int,
    projector_height: int,
) -> tuple[float, float, float, float]:
    px0 = max(0.0, float(np.min(pts_p[:, 0])) - margin_px)
    py0 = max(0.0, float(np.min(pts_p[:, 1])) - margin_px)
    px1 = min(float(projector_width - 1), float(np.max(pts_p[:, 0])) + margin_px)
    py1 = min(float(projector_height - 1), float(np.max(pts_p[:, 1])) + margin_px)
    return px0, py0, px1, py1


def _clamp_roi_to_projector_canvas(
    roi_xyxy: tuple[int, int, int, int],
    projector_wh: tuple[int, int],
) -> tuple[int, int, int, int]:
    rx0, ry0, rx1, ry1 = roi_xyxy
    pw, ph = projector_wh
    rx0 = max(0, min(rx0, pw - 2))
    ry0 = max(0, min(ry0, ph - 2))
    rx1 = max(rx0 + 2, min(rx1, pw))
    ry1 = max(ry0 + 2, min(ry1, ph))
    return rx0, ry0, rx1, ry1


def _roi_rect_with_aspect_final(
    rx0: int, ry0: int, rx1: int, ry1: int
) -> tuple[int, int, int, int, float]:
    roi_w = rx1 - rx0
    roi_h = ry1 - ry0
    aspect_final = roi_w / max(roi_h, 1)
    return rx0, ry0, rx1, ry1, aspect_final


def _expand_margin_bbox_to_roi_rect(
    bbox_xyxy: tuple[float, float, float, float],
    projector_wh: tuple[int, int],
) -> tuple[int, int, int, int, float]:
    px0, py0, px1, py1 = bbox_xyxy
    pw, ph = projector_wh
    aspect = (px1 - px0) / max(py1 - py0, 1e-6)
    rx0, ry0, rx1, ry1 = _bbox_aspect_expand(px0, py0, px1, py1, aspect)
    rx0, ry0, rx1, ry1 = _clamp_roi_to_projector_canvas((rx0, ry0, rx1, ry1), (pw, ph))
    return _roi_rect_with_aspect_final(rx0, ry0, rx1, ry1)


def _refined_projector_roi(
    pts_p: np.ndarray,
    margin_px: int,
    projector_width: int,
    projector_height: int,
) -> tuple[int, int, int, int, float]:
    px0, py0, px1, py1 = _projector_points_margin_bbox(
        pts_p, margin_px, projector_width, projector_height
    )
    return _expand_margin_bbox_to_roi_rect(
        (px0, py0, px1, py1), (projector_width, projector_height)
    )


def _refined_roi_and_quads(
    inputs: OverlapCalibrationInputs,
    pts_p: np.ndarray,
    homography_proj_rgb: np.ndarray,
    homography_proj_nir: np.ndarray,
) -> tuple[tuple[int, int, int, int], float, tuple[np.ndarray, np.ndarray]]:
    pw, ph = int(inputs.projector_width), int(inputs.projector_height)
    rx0, ry0, rx1, ry1, aspect_final = _refined_projector_roi(
        pts_p, inputs.margin_px, pw, ph
    )
    roi_xyxy = (rx0, ry0, rx1, ry1)
    quad_pair = _projector_corners_to_camera_quads(
        roi_xyxy, homography_proj_rgb, homography_proj_nir
    )
    return roi_xyxy, aspect_final, quad_pair


def _projector_corners_to_camera_quads(
    roi_xyxy: tuple[int, int, int, int],
    homography_proj_rgb: np.ndarray,
    homography_proj_nir: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rx0, ry0, rx1, ry1 = roi_xyxy
    rect_p = np.asarray(
        [[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]],
        dtype=np.float64,
    ).reshape(-1, 1, 2)
    quad_rgb = cv.perspectiveTransform(rect_p, homography_proj_rgb).reshape(4, 2)
    quad_nir = cv.perspectiveTransform(rect_p, homography_proj_nir).reshape(4, 2)
    return quad_rgb, quad_nir


def _overlap_rgb_nir_crops(
    inputs: OverlapCalibrationInputs,
    quad_rgb: np.ndarray,
    quad_nir: np.ndarray,
    aspect_final: float,
) -> tuple[Dict[str, int], Dict[str, int]]:
    rh, rw = inputs.rgb_frame.shape[:2]
    nh, nw = inputs.nir_frame.shape[:2]
    return (
        _quad_axis_aligned_crop(quad_rgb, rw, rh, aspect_final),
        _quad_axis_aligned_crop(quad_nir, nw, nh, aspect_final),
    )


class _OverlapHomographySolve(NamedTuple):
    """Intermediate homography + ROI state for :func:`_overlap_build_calibration_result`."""

    mutual_count: int
    homography_proj_rgb: np.ndarray
    homography_proj_nir: np.ndarray
    rms_r: float
    rms_n: float
    roi_xyxy: tuple[int, int, int, int]
    aspect_final: float
    quad_pair: tuple[np.ndarray, np.ndarray]


def _overlap_build_calibration_result(
    inputs: OverlapCalibrationInputs,
    solve: _OverlapHomographySolve,
) -> OverlapCalibrationResult:
    crop1, crop2 = _overlap_rgb_nir_crops(
        inputs, solve.quad_pair[0], solve.quad_pair[1], solve.aspect_final
    )
    rx0, ry0, rx1, ry1 = solve.roi_xyxy
    return OverlapCalibrationResult(
        mutual_corner_count=solve.mutual_count,
        proj_to_rgb_homography=solve.homography_proj_rgb.astype(np.float64),
        proj_to_nir_homography=solve.homography_proj_nir.astype(np.float64),
        crop1=crop1,
        crop2=crop2,
        proj_roi_xywh=(rx0, ry0, rx1 - rx0, ry1 - ry0),
        reproj_rms_rgb=solve.rms_r,
        reproj_rms_nir=solve.rms_n,
    )


def _overlap_finish_from_mutual_points(
    inputs: OverlapCalibrationInputs,
    mutual: list[int],
    pts_p: np.ndarray,
    pts_r: np.ndarray,
    pts_n: np.ndarray,
) -> OverlapCalibrationResult:
    h_rgb, h_nir, rms_r, rms_n = _homographies_and_rms(pts_p, pts_r, pts_n)
    roi_xyxy, aspect_final, quad_pair = _refined_roi_and_quads(
        inputs, pts_p, h_rgb, h_nir
    )
    return _overlap_build_calibration_result(
        inputs,
        _OverlapHomographySolve(
            len(mutual),
            h_rgb,
            h_nir,
            rms_r,
            rms_n,
            roi_xyxy,
            aspect_final,
            quad_pair,
        ),
    )


def _overlap_calibration_from_charuco(
    inputs: OverlapCalibrationInputs,
    proj_map: Dict[int, np.ndarray],
    board: cv.aruco.CharucoBoard,
    dictionary: cv.aruco.Dictionary,
) -> OverlapCalibrationResult:
    rgb_g = _to_gray_u8_rgb(inputs.rgb_frame)
    nir_g = _to_gray_u8_rgb(inputs.nir_frame)
    cc_r, ci_r = _detect_charuco(rgb_g, board, dictionary)
    cc_n, ci_n = _detect_charuco(nir_g, board, dictionary)
    if cc_r is None or cc_n is None:
        raise RuntimeError(
            "Kalibrierung nicht möglich. Bitte sicherstellen, dass sich das Kalibrierobjekt "
            "vollständig im Bild befindet."
        )
    mutual, pts_p, pts_r, pts_n = _mutual_charuco_correspondences(
        proj_map, cc_r, ci_r, cc_n, ci_n
    )
    return _overlap_finish_from_mutual_points(inputs, mutual, pts_p, pts_r, pts_n)


def compute_overlap_calibration(inputs: OverlapCalibrationInputs) -> OverlapCalibrationResult:
    """
    Use the same board definition as shown on the projector (native WxH).

    Frames must be the uncropped full-sensor images as used elsewhere in the app
    (already rotated if the worker applies rotate_180).
    """
    layout = inputs.layout or CharucoLayout()
    pw, ph = int(inputs.projector_width), int(inputs.projector_height)
    board_bgr, board, dictionary = build_charuco_board_image(pw, ph, layout)
    proj_map = build_projector_corner_map(board_bgr, board, dictionary)
    if len(proj_map) < 6:
        raise RuntimeError(
            f"Konnte das synthetische Muster nicht auswerten ({len(proj_map)} Ecken)."
        )
    return _overlap_calibration_from_charuco(inputs, proj_map, board, dictionary)


def homography_to_list(matrix: np.ndarray) -> List[List[float]]:
    """Convert a 3x3 homography matrix to nested Python float lists."""
    return matrix.reshape(3, 3).astype(float).tolist()
