NIR pipeline controller
==============================================

NIR vein pipeline orchestration: hand mask from RGB, kwargs from the GUI, worker jobs.

Bridges the main camera GUI to :py:func:`hand_segmentation.segment_hand_from_background`,
:py:func:`camera_calibration.apply_crop`, and the threaded NIR processing worker via Qt
signals. Debounces processed-preview updates with a single-shot timer.

.. default-domain:: py
.. autoclass:: nir_pipeline_controller::NirPipelineController
   :members:
   :special-members: __init__
