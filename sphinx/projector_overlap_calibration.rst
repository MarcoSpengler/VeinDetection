Projector Overlap Calibration
==============================================

ChArUco-based overlap calibration: projector ↔ RGB (Cam1) ↔ NIR (Cam2).

Projects a synthetic board at native projector resolution, detects corners in
both camera frames, estimates homographes, then derives axis-aligned crops
with a common aspect ratio that cover the mutual projector ROI.

.. default-domain:: py
.. autoclass:: projector_overlap_calibration::CharucoLayout
   :members:
.. autoclass:: projector_overlap_calibration::OverlapCalibrationResult
   :members:
.. autoclass:: projector_overlap_calibration::OverlapCalibrationInputs
   :members:
.. autofunction:: projector_overlap_calibration::build_charuco_board_image
.. autofunction:: projector_overlap_calibration::build_projector_corner_map
.. autofunction:: projector_overlap_calibration::compute_overlap_calibration
.. autofunction:: projector_overlap_calibration::homography_to_list
