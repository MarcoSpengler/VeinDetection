Processing Pipeline
==============================================

NIR processing pipeline — receives NIR image and segmentation mask and returns vein mask.
Performs preprocessing and vein-segmentation.

OpenCV `cv2` uses NumPy arrays as images: dtype uint8, shape (H, W) grayscale
or (H, W, 3) for color. That is exactly the format the camera frames are in,
so we can use the frames for cv2 functions (CLAHE, GaussianBlur, etc.) without reshaping them.
In case cv2.cvtColor is used, note the GUI path uses RGB order for multichannel frames.

Unless stated otherwise, all functions return a NumPy array in the shape of a cv2 image (= the shape of a camera frame).

.. default-domain:: py
.. autoclass:: processing_pipeline::PreprocessNirParams
   :members:
.. autoclass:: processing_pipeline::ProcessImagesParams
   :members:
.. autofunction:: processing_pipeline::process_images
.. autofunction:: processing_pipeline::preprocess_nir
.. autofunction:: processing_pipeline::refine_binary_vein_mask
.. autofunction:: processing_pipeline::inpaint_hair
.. autofunction:: processing_pipeline::generate_hair_mask
.. autofunction:: processing_pipeline::apply_mask
.. autofunction:: processing_pipeline::apply_clahe
.. autofunction:: processing_pipeline::apply_gauss
.. autofunction:: processing_pipeline::apply_morph_close
.. autofunction:: processing_pipeline::apply_2dfilter