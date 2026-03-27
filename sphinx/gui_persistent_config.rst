GUI persistent configuration
==============================================

Load and save the camera GUI configuration from a JSON file.

The settings file lives at the project root (next to ``src``), default name
``camera_gui.json``. Values are merged into :py:data:`DEFAULT_GUI_CONFIG` so new
keys added in code still get defaults when absent from the file.

.. seealso::

   The :py:class:`camera_app.CameraApp` reads this dict for crop rectangles, NIR processing
   parameters, camera exposure, overlap homographies, and window geometry.

.. default-domain:: py
.. autodata:: gui_persistent_config::CONFIG_PATH
.. autodata:: gui_persistent_config::DEFAULT_GUI_CONFIG
# :annotation: dict
.. autofunction:: gui_persistent_config::config_file_path
.. autofunction:: gui_persistent_config::load_gui_config
.. autofunction:: gui_persistent_config::save_gui_config
