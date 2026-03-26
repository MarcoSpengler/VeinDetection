Camera Calibration
==============================================

Calibration and display mapping configuration.

Crop rectangles match the GUI convention: pixels removed from each side
(left, right, top, bottom) of the full sensor frame. A future homography or
warp can be layered on top without changing segmentation output coordinates
(segmentation stays in full-frame space; mapping applies when projecting).

.. default-domain:: py
.. autoclass:: camera_calibration::CropRect
   :members:
.. autoclass:: camera_calibration::ProjectionMappingConfig
   :members:
.. autofunction:: camera_calibration::apply_crop
