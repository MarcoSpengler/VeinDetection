Class diagram
============================================

Overview of the main application types: the PyQt GUI, threaded workers, small orchestration
controllers, and plain data holders used for calibration and hand masking. Arrows follow common
UML-style reading: inheritance (hollow triangle in Mermaid), composition, and associations.

Every ``class`` defined under ``src/`` appears below. Layers that are **functions only** (no extra
types in this repo) are shown as ``<<module>>`` boxes so the vein pipeline, JSON config, and overlap
calibration helpers are not omitted. The executable entry point (:file:`main.py`) constructs
``QApplication`` and a ``mycam`` camera manager from outside this tree; they are not drawn here.

.. mermaid::

   classDiagram
       direction TB

       class QObject {
           <<PyQt5>>
       }
       class QWidget {
           <<PyQt5>>
       }
       class QThread {
           <<PyQt5>>
       }

       QObject <|-- QWidget
       QObject <|-- QThread
       QObject <|-- CameraWorker
       QObject <|-- HandSegmentationWorker
       QObject <|-- NirPipelineWorker
       QWidget <|-- CameraApp
       QWidget <|-- ProjectorOverlayWindow

       class CameraApp {
           +main GUI, wiring
       }
       class InitializationController {
           +boot countdown, bg capture
       }
       class ProjectorController {
           +overlay lifecycle, white phase
       }
       class NirPipelineController {
           +hand mask, pipeline kwargs, debounce
       }
       class CameraWorker {
           +SDK capture, frames
       }
       class HandSegmentationWorker {
           +RGB hand mask, previews
       }
       class NirPipelineWorker {
           +process_images thread
       }
       class ProjectorOverlayWindow {
           +fullscreen projector UI
       }

       class CropRect {
           <<data>>
       }
       class HandSegmentationResult {
           <<data>>
       }
       class CharucoLayout {
           <<data>>
       }
       class OverlapCalibrationResult {
           <<data>>
       }

       class processing_pipeline {
           <<module>>
           process_images preprocess_nir
       }
       class gui_persistent_config {
           <<module>>
           load_gui_config save_gui_config
       }
       class projector_overlap_calibration {
           <<module>>
           compute_overlap_calibration build_charuco_board_image
       }
       class hand_segmentation {
           <<module>>
           segment_hand_from_background blend_overlay_rgb
       }
       class camera_calibration {
           <<module>>
           apply_crop (CropRect lives here)
       }

       CameraApp *-- InitializationController : _init_controller
       CameraApp *-- ProjectorController : _projector_controller
       CameraApp *-- NirPipelineController : _nir_controller
       CameraApp o-- CameraWorker : cam_thread1 (RGB)
       CameraApp o-- CameraWorker : cam_thread2 (NIR)
       CameraApp o-- HandSegmentationWorker : _seg_worker
       CameraApp o-- NirPipelineWorker : _nir_pipeline_worker
       CameraApp o-- QThread : _seg_thread
       CameraApp o-- QThread : _nir_pipeline_thread
       CameraApp ..> gui_persistent_config : JSON state
       CameraApp ..> projector_overlap_calibration : overlap / ChArUco flow

       ProjectorController ..> ProjectorOverlayWindow : creates / drives
       NirPipelineController ..> CropRect : apply_crop / CropRect
       InitializationController ..> CameraApp : app

       NirPipelineWorker ..> processing_pipeline : process_images
       HandSegmentationWorker ..> hand_segmentation : segment_*, blend…
       HandSegmentationWorker ..> camera_calibration : apply_crop
       NirPipelineController ..> hand_segmentation : segment_hand_from_background
       NirPipelineController ..> camera_calibration : apply_crop

       HandSegmentationWorker ..> HandSegmentationResult : via segment_hand_from_background
       CharucoLayout ..> OverlapCalibrationResult : via compute_overlap_calibration
