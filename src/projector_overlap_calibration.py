"""
ChArUco-based overlap calibration: projector ↔ RGB (Cam1) ↔ NIR (Cam2).

Projects a synthetic board at native projector resolution, detects corners in
both camera frames, estimates homographies, then derives axis-aligned crops
with a common aspect ratio that covers the mutual projector ROI.

Main entry points:

* :py:func:`build_charuco_board_image` — render the pattern for display.
* :py:func:`compute_overlap_calibration` — estimate homographies and GUI crops
  from full-frame RGB/NIR captures.
* :py:func:`homography_to_list` — serialize a 3×3 matrix for JSON storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

import cv2 as cv


@dataclass
class CharucoLayout:
    """
    OpenCV ChArUco board geometry (see :py:func:`_make_board`).

    :ivar squares_x: Number of chessboard squares along the horizontal axis.
    :vartype squares_x: int

    :ivar squares_y: Number of chessboard squares along the vertical axis.
    :vartype squares_y: int

    :ivar square_length: Chessboard square side length in arbitrary consistent units.
    :vartype square_length: float

    :ivar marker_length: ArUco marker side length (same unit as ``square_length``).
    :vartype marker_length: float

    :ivar dictionary_id: OpenCV ArUco predefined dictionary id (e.g. ``cv.aruco.DICT_5X5_100``).
    :vartype dictionary_id: int
    """

    squares_x: int = 16
    squares_y: int = 12
    square_length: float = 1.0
    marker_length: float = 0.75
    dictionary_id: int = cv.aruco.DICT_5X5_100


@dataclass
class OverlapCalibrationResult:
    """
    Outputs of :py:func:`compute_overlap_calibration` (homographies, crops, metrics).

    :ivar mutual_corner_count: Number of ChArUco corner ids jointly visible in
        projector synthesis, RGB, and NIR.
    :vartype mutual_corner_count: int

    :ivar proj_to_rgb_H: 3×3 homography mapping projector pixels ``(x, y, 1)`` to RGB camera pixels.
    :vartype proj_to_rgb_H: numpy.ndarray

    :ivar proj_to_nir_H: 3×3 homography mapping projector pixels ``(x, y, 1)`` to NIR camera pixels.
    :vartype proj_to_nir_H: numpy.ndarray

    :ivar crop1: Axis-aligned GUI crop for the RGB full frame (``left``, ``right``, ``top``, ``bottom``).
    :vartype crop1: dict[str, int]

    :ivar crop2: Axis-aligned GUI crop for the NIR full frame (same keys as ``crop1``).
    :vartype crop2: dict[str, int]

    :ivar proj_roi_xywh: Axis-aligned projector ROI ``(x, y, width, height)`` used as the mutual overlap.
    :vartype proj_roi_xywh: tuple[int, int, int, int]

    :ivar reproj_rms_rgb: RMS reprojection error in pixels for ``proj_to_rgb_H``.
    :vartype reproj_rms_rgb: float

    :ivar reproj_rms_nir: RMS reprojection error in pixels for ``proj_to_nir_H``.
    :vartype reproj_rms_nir: float
    """

    mutual_corner_count: int
    proj_to_rgb_H: np.ndarray
    proj_to_nir_H: np.ndarray
    crop1: Dict[str, int]
    crop2: Dict[str, int]
    proj_roi_xywh: Tuple[int, int, int, int]
    reproj_rms_rgb: float
    reproj_rms_nir: float


def _make_board(layout: CharucoLayout) -> Tuple[cv.aruco.CharucoBoard, cv.aruco.Dictionary]:
    """
    Build an OpenCV :class:`cv2.aruco.CharucoBoard` and its marker dictionary.

    :param layout: Board geometry and ArUco dictionary id.
    :type layout: CharucoLayout

    :returns: ``(board, dictionary)`` for detection and rendering.
    :rtype: tuple
    """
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

    OpenCV ``generateImage`` expects ``outSize = (width, height)``.

    :param projector_width: Projector horizontal resolution in pixels.
    :type projector_width: int

    :param projector_height: Projector vertical resolution in pixels.
    :type projector_height: int

    :param layout: Board definition; default is a new :class:`CharucoLayout`.
    :type layout: CharucoLayout or None

    :returns: ``(image_bgr, board, dictionary)`` — image is ``uint8`` BGR, same
        size as the projector; ``board`` and ``dictionary`` match :py:func:`_make_board`.
    :rtype: tuple[numpy.ndarray, cv2.aruco.CharucoBoard, cv2.aruco.Dictionary]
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
    """
    Convert an image to single-channel ``uint8`` gray for ChArUco detection.

    :param img: Grayscale ``(H, W)`` or BGR ``(H, W, 3)`` image.
    :type img: numpy.ndarray

    :returns: Grayscale ``uint8`` array, shape ``(H, W)``.
    :rtype: numpy.ndarray
    """
    if img.ndim == 2:
        return img
    # Prefer caller passing gray; if 3-channel, assume BGR (OpenCV) unless small heuristic fails
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY)


def _normalize_charuco_output(
    charuco_corners,
    charuco_ids,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Normalize ChArUco detector output to ``Nx1x2`` float32 corners and ``(N, 1)`` int32 ids.

    :param charuco_corners: Raw corner array from OpenCV, or ``None``.
    :type charuco_corners: numpy.ndarray or None

    :param charuco_ids: Raw id array from OpenCV, or ``None``.
    :type charuco_ids: numpy.ndarray or None

    :returns: ``(corners, ids)`` or ``(None, None)`` if input is empty or invalid.
    :rtype: tuple[numpy.ndarray or None, numpy.ndarray or None]
    """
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
    """
    Detect ChArUco corners in a grayscale image (CharucoDetector, or legacy API).

    :param gray: Grayscale image, shape ``(H, W)``, ``uint8``.
    :type gray: numpy.ndarray

    :param board: Board instance matching the projected pattern.
    :type board: cv2.aruco.CharucoBoard

    :param dictionary: ArUco dictionary used when creating ``board``.
    :type dictionary: cv2.aruco.Dictionary

    :returns: ``(charuco_corners, charuco_ids)`` with shapes ``(N, 1, 2)`` and ``(N, 1)``,
        or ``(None, None)`` if detection fails.
    :rtype: tuple[numpy.ndarray or None, numpy.ndarray or None]
    """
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
    Map each detected ChArUco corner id to ``(u, v)`` projector pixel coordinates.

    Runs detection on the same BGR image that is shown on the projector (native resolution).

    :param board_bgr: Rendered pattern image (BGR), same size as the projector framebuffer.
    :type board_bgr: numpy.ndarray

    :param board: ChArUco board definition used to generate ``board_bgr``.
    :type board: cv2.aruco.CharucoBoard

    :param dictionary: ArUco dictionary paired with ``board``.
    :type dictionary: cv2.aruco.Dictionary

    :returns: Mapping ``corner_id ->`` array ``[u, v]`` (float64) in projector pixels.
        Empty if no corners are found.
    :rtype: dict[int, numpy.ndarray]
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
    """
    Root-mean-square reprojection error for a 3×3 homography ``H``.

    :param H: 3×3 homography mapping homogeneous ``src`` to ``dst`` space.
    :type H: numpy.ndarray

    :param src: Source points, shape ``(N, 2)``.
    :type src: numpy.ndarray

    :param dst: Destination points, shape ``(N, 2)``.
    :type dst: numpy.ndarray

    :returns: RMS error in the same units as pixel coordinates (typically pixels).
    :rtype: float
    """
    if src.shape[0] == 0:
        return 0.0
    ones = np.ones((src.shape[0], 1), dtype=np.float64)
    hom = np.hstack([src, ones])
    pred = (H @ hom.T).T
    pred = pred[:, :2] / pred[:, 2:3]
    err = np.linalg.norm(pred - dst, axis=1)
    return float(np.sqrt(np.mean(err**2)))


def _bbox_aspect_expand(x0: float, y0: float, x1: float, y1: float, aspect_wh: float):
    """
    Expand an axis-aligned box so that ``width / height`` equals ``aspect_wh``.

    :param x0: Left edge of the bounding box.
    :type x0: float

    :param y0: Top edge of the bounding box.
    :type y0: float

    :param x1: Right edge of the bounding box.
    :type x1: float

    :param y1: Bottom edge of the bounding box.
    :type y1: float

    :param aspect_wh: Desired width divided by height.
    :type aspect_wh: float

    :returns: ``(nx0, ny0, nx1, ny1)`` integer-rounded corners of the expanded box.
    :rtype: tuple[int, int, int, int]
    """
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
    Build a GUI crop dict from a quadrilateral projected into a camera image.

    The quad is bounded, expanded to ``aspect_wh``, clamped to the frame, and converted
    to ``left`` / ``right`` / ``top`` / ``bottom`` strip counts (see :py:class:`camera_calibration.CropRect`).

    :param quad_xy: Four corners in pixel coordinates, shape ``(4, 2)``.
    :type quad_xy: numpy.ndarray

    :param frame_w: Full frame width in pixels.
    :type frame_w: int

    :param frame_h: Full frame height in pixels.
    :type frame_h: int

    :param aspect_wh: Target width/height ratio for the crop bounding box.
    :type aspect_wh: float

    :returns: Dict with keys ``left``, ``right``, ``top``, ``bottom`` (non-negative integers).
    :rtype: dict[str, int]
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
    Estimate projector→RGB and projector→NIR homographies from one capture pair.

    Uses the same ChArUco board as :py:func:`build_charuco_board_image` at native
    ``projector_width`` × ``projector_height``. Correspondences require corners visible
    in the synthetic projector map, the RGB frame, and the NIR frame.

    :param rgb_frame: Full RGB (Cam1) image, shape ``(H, W)`` or ``(H, W, 3)`` (RGB order).
    :type rgb_frame: numpy.ndarray

    :param nir_frame: Full NIR (Cam2) image, same shape conventions as ``rgb_frame``.
    :type nir_frame: numpy.ndarray

    :param projector_width: Projector resolution width (must match the displayed pattern).
    :type projector_width: int

    :param projector_height: Projector resolution height.
    :type projector_height: int

    :param layout: Board geometry; default is a new :class:`CharucoLayout`.
    :type layout: CharucoLayout or None

    :param margin_px: Extra pixels padded around the mutual projector corner bbox when forming the ROI.
    :type margin_px: int

    :returns: Homographies, per-camera GUI crops, projector ROI, and reprojection RMS values.
    :rtype: OverlapCalibrationResult

    :raises RuntimeError: Too few corners detected on the synthetic board, in either camera,
        or insufficient mutual correspondences; or homography estimation failed.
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
    """
    Convert a 3×3 homography to nested Python floats (e.g. for JSON in ``overlap_homographies``).

    :param H: Homography matrix, shape ``(3, 3)`` or flattenable to nine elements.
    :type H: numpy.ndarray

    :returns: ``3`` lists of ``3`` floats each (row-major).
    :rtype: list[list[float]]
    """
    return H.reshape(3, 3).astype(float).tolist()
