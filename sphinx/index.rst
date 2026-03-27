.. Vein Segmentation documentation master file, created by
   sphinx-quickstart on Thu Mar 26 13:06:15 2026.

Concept Hack 2026: Vein Segmentation
================================================

This documentation covers the Python code written by Eva Pohlen and Marco Spengler for the lecture
"ConceptHack: Development of Methods for Medical Data Analysis", held in Sion, Switzerland, 23rd to 27th of March, 2026,
by the chair for Diagnostische Sensorik, University of Augsburg.

This program is designed to recognize veins using a specific setup of two cameras, one RBG and one NIR, and project the
veins live onto the subject's skin via an integrated projector.

The vein detection logic can be found in :doc:`processing_pipeline` and :doc:`hand_segmentation`, while all other
files concern GUI, runtime routines, and camera control elements.


Class Diagram
--------------------------------------------------
.. toctree::
   class_diagram

Code Documentation
--------------------------------------------------
.. toctree::
   processing_pipeline
   hand_segmentation
   camera_calibration
   projector_overlap_calibration
   segmentation_worker
   camera_worker
   initialization_controller
   nir_pipeline_controller
   projector_controller
   projector_window
   settings_dialog
   gui_persistent_config
   camera_app

Unit Tests
----------------------------------------------------
.. toctree::
   projector_overlap_calibration_test
