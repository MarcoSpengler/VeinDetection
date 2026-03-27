import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

import src.projector_overlap_calibration as poc

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


def _as_charuco(points_xy: np.ndarray, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    corners = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    ids_arr = np.asarray(ids, dtype=np.int32).reshape(-1, 1)
    return corners, ids_arr


class TestProjectorOverlapCalibration(unittest.TestCase):
    def test_compute_overlap_calibration_success(self) -> None:
        """
        Calibrates successfully with consistent mocked ChArUco points and homographies.
        """
        proj_pts = np.array(
            [[10, 10], [30, 10], [50, 10], [10, 30], [30, 30], [50, 30]],
            dtype=np.float64,
        )
        ids = [0, 1, 2, 3, 4, 5]
        proj_map = {i: proj_pts[i] for i in ids}

        rgb_pts = proj_pts + np.array([100.0, 50.0], dtype=np.float64)
        nir_pts = proj_pts + np.array([120.0, 40.0], dtype=np.float64)
        cc_r, ci_r = _as_charuco(rgb_pts, ids)
        cc_n, ci_n = _as_charuco(nir_pts, ids)

        H_pr = np.array([[1.0, 0.0, 100.0], [0.0, 1.0, 50.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_pn = np.array([[1.0, 0.0, 120.0], [0.0, 1.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        def fake_find_homography(src: np.ndarray, dst: np.ndarray, *_args):
            if np.allclose(dst, rgb_pts):
                return H_pr, np.ones((len(src), 1), dtype=np.uint8)
            return H_pn, np.ones((len(src), 1), dtype=np.uint8)

        def fake_perspective_transform(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
            flat = pts.reshape(-1, 2)
            ones = np.ones((flat.shape[0], 1), dtype=np.float64)
            hom = np.hstack([flat, ones])
            mapped = (H @ hom.T).T
            mapped = mapped[:, :2] / mapped[:, 2:3]
            return mapped.reshape(-1, 1, 2)

        with (
            patch.object(poc, "build_charuco_board_image",
                         return_value=(np.zeros((10, 10, 3), dtype=np.uint8), object(), object())),
            patch.object(poc, "build_projector_corner_map", return_value=proj_map),
            patch.object(poc, "_detect_charuco", side_effect=[(cc_r, ci_r), (cc_n, ci_n)]),
            patch.object(poc.cv, "findHomography", side_effect=fake_find_homography),
            patch.object(poc.cv, "perspectiveTransform", side_effect=fake_perspective_transform),
        ):
            rgb_frame = np.zeros((300, 400, 3), dtype=np.uint8)
            nir_frame = np.zeros((300, 400), dtype=np.uint8)
            result = poc.compute_overlap_calibration(
                poc.OverlapCalibrationInputs(
                    rgb_frame=rgb_frame,
                    nir_frame=nir_frame,
                    projector_width=1920,
                    projector_height=1080,
                    margin_px=0,
                )
            )

        self.assertEqual(result.mutual_corner_count, 6)
        self.assertTrue(np.allclose(result.proj_to_rgb_homography, H_pr))
        self.assertTrue(np.allclose(result.proj_to_nir_homography, H_pn))
        self.assertGreaterEqual(result.reproj_rms_rgb, 0.0)
        self.assertGreaterEqual(result.reproj_rms_nir, 0.0)

        for crop in (result.crop1, result.crop2):
            for key in ("left", "right", "top", "bottom"):
                self.assertIn(key, crop)
                self.assertGreaterEqual(crop[key], 0)

        x, y, w, h = result.proj_roi_xywh
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)

    def test_compute_overlap_calibration_raises_with_too_few_mutual_points(self) -> None:
        """
        Raises a runtime error when fewer than six mutual corner IDs are available.
        """
        proj_pts = np.array(
            [[10, 10], [30, 10], [50, 10], [10, 30], [30, 30], [50, 30]],
            dtype=np.float64,
        )
        proj_map = {i: proj_pts[i] for i in range(6)}

        rgb_ids = [0, 1, 2, 3, 4, 5]
        nir_ids = [0, 1, 2, 3, 4]
        cc_r, ci_r = _as_charuco(proj_pts + np.array([3.0, 4.0]), rgb_ids)
        cc_n, ci_n = _as_charuco(proj_pts[:5] + np.array([6.0, 2.0]), nir_ids)

        with (
            patch.object(poc, "build_charuco_board_image",
                         return_value=(np.zeros((10, 10, 3), dtype=np.uint8), object(), object())),
            patch.object(poc, "build_projector_corner_map", return_value=proj_map),
            patch.object(poc, "_detect_charuco", side_effect=[(cc_r, ci_r), (cc_n, ci_n)]),
        ):
            with self.assertRaisesRegex(RuntimeError, "Kalibrierung nicht möglich"):
                poc.compute_overlap_calibration(
                    poc.OverlapCalibrationInputs(
                        rgb_frame=np.zeros((120, 160), dtype=np.uint8),
                        nir_frame=np.zeros((120, 160), dtype=np.uint8),
                        projector_width=1280,
                        projector_height=720,
                    )
                )

    def test_compute_overlap_calibration_raises_when_projector_map_too_small(self) -> None:
        """
        Raises a runtime error if the synthetic projector board yields too few detected corners.
        """
        with (
            patch.object(poc, "build_charuco_board_image",
                         return_value=(np.zeros((10, 10, 3), dtype=np.uint8), object(), object())),
            patch.object(poc, "build_projector_corner_map", return_value={0: np.array([1.0, 1.0])}),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetische Muster nicht auswerten"):
                poc.compute_overlap_calibration(
                    poc.OverlapCalibrationInputs(
                        rgb_frame=np.zeros((120, 160), dtype=np.uint8),
                        nir_frame=np.zeros((120, 160), dtype=np.uint8),
                        projector_width=1280,
                        projector_height=720,
                    )
                )

    def test_compute_overlap_calibration_raises_when_charuco_missing_in_camera_frames(self) -> None:
        """
        Raises a runtime error when ChArUco detection fails in one or both camera frames.
        """
        proj_pts = np.array(
            [[10, 10], [30, 10], [50, 10], [10, 30], [30, 30], [50, 30]],
            dtype=np.float64,
        )
        proj_map = {i: proj_pts[i] for i in range(6)}
        with (
            patch.object(poc, "build_charuco_board_image",
                         return_value=(np.zeros((10, 10, 3), dtype=np.uint8), object(), object())),
            patch.object(poc, "build_projector_corner_map", return_value=proj_map),
            patch.object(poc, "_detect_charuco", side_effect=[(None, None), (None, None)]),
        ):
            with self.assertRaisesRegex(RuntimeError, "Kalibrierung nicht möglich"):
                poc.compute_overlap_calibration(
                    poc.OverlapCalibrationInputs(
                        rgb_frame=np.zeros((120, 160), dtype=np.uint8),
                        nir_frame=np.zeros((120, 160), dtype=np.uint8),
                        projector_width=1280,
                        projector_height=720,
                    )
                )

    def test_compute_overlap_calibration_raises_when_homography_fails(self) -> None:
        """
        Raises a runtime error when OpenCV homography estimation returns invalid matrices.
        """
        proj_pts = np.array(
            [[10, 10], [30, 10], [50, 10], [10, 30], [30, 30], [50, 30]],
            dtype=np.float64,
        )
        ids = [0, 1, 2, 3, 4, 5]
        proj_map = {i: proj_pts[i] for i in ids}
        cc_r, ci_r = _as_charuco(proj_pts + np.array([5.0, 5.0]), ids)
        cc_n, ci_n = _as_charuco(proj_pts + np.array([8.0, 2.0]), ids)
        with (
            patch.object(poc, "build_charuco_board_image",
                         return_value=(np.zeros((10, 10, 3), dtype=np.uint8), object(), object())),
            patch.object(poc, "build_projector_corner_map", return_value=proj_map),
            patch.object(poc, "_detect_charuco", side_effect=[(cc_r, ci_r), (cc_n, ci_n)]),
            patch.object(poc.cv, "findHomography", side_effect=[(None, None), (None, None)]),
        ):
            with self.assertRaisesRegex(RuntimeError, "Homographie-Schätzung fehlgeschlagen"):
                poc.compute_overlap_calibration(
                    poc.OverlapCalibrationInputs(
                        rgb_frame=np.zeros((120, 160), dtype=np.uint8),
                        nir_frame=np.zeros((120, 160), dtype=np.uint8),
                        projector_width=1280,
                        projector_height=720,
                    )
                )

    def test_normalize_charuco_output_accepts_flat_shapes(self) -> None:
        """
        Normalizes flat corner/id arrays into (N,1,2) and (N,1), compatible with OpenCV.
        """
        corners = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
        ids = np.array([10, 11, 12, 13], dtype=np.int32)
        cc, ci = poc._normalize_charuco_output(corners, ids)
        self.assertIsNotNone(cc)
        self.assertIsNotNone(ci)
        self.assertEqual(cc.shape, (4, 1, 2))
        self.assertEqual(ci.shape, (4, 1))

    def test_normalize_charuco_output_rejects_too_few_points(self) -> None:
        """
        Rejects detections with fewer than four points by returning (None, None).
        """
        corners = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        ids = np.array([10, 11, 12], dtype=np.int32)
        cc, ci = poc._normalize_charuco_output(corners, ids)
        self.assertIsNone(cc)
        self.assertIsNone(ci)

    def test_quad_axis_aligned_crop_clamps_to_frame(self) -> None:
        """
        Clamps an out-of-bounds overlap quad to a valid non-negative crop rectangle.
        """
        quad = np.array([[-50.0, -30.0], [250.0, -30.0], [250.0, 180.0], [-50.0, 180.0]], dtype=np.float64)
        crop = poc._quad_axis_aligned_crop(quad_xy=quad, frame_w=200, frame_h=120, aspect_wh=16.0 / 9.0)
        for key in ("left", "right", "top", "bottom"):
            self.assertGreaterEqual(crop[key], 0)
        kept_w = 200 - crop["left"] - crop["right"]
        kept_h = 120 - crop["top"] - crop["bottom"]
        self.assertGreater(kept_w, 0)
        self.assertGreater(kept_h, 0)

    def test_quad_axis_aligned_crop_returns_full_frame_on_degenerate_quad(self) -> None:
        """
        Returns zero crop values when the projected quad is degenerate.
        """
        quad = np.array([[12.0, 12.0], [12.0, 12.0], [12.0, 12.0], [12.0, 12.0]], dtype=np.float64)
        crop = poc._quad_axis_aligned_crop(quad_xy=quad, frame_w=200, frame_h=120, aspect_wh=1.0)
        self.assertEqual(crop, {"left": 0, "right": 0, "top": 0, "bottom": 0})


if __name__ == "__main__":
    unittest.main()
