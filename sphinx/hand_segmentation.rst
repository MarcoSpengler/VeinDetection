Hand Segmentation
==============================================

Class and functions to identify the region of interest by differentiating the received image from the captured
background. Hence, any object captured by the RGB camera will be marked as ROI.

Outputs are ``uint8`` masks in full sensor space; cropping is applied in the GUI.

Most code paths require OpenCV; import fails at call time if OpenCV is missing.

.. default-domain:: py
.. autoclass:: hand_segmentation::HandSegmentationResult
   :members:
.. autoclass:: hand_segmentation::HandSegmentationParams
   :members:
.. autofunction:: hand_segmentation::segment_hand_from_background
.. autofunction:: hand_segmentation::blend_overlay_rgb
.. autofunction:: hand_segmentation::mask_preview_rgb
