# flake8: noqa
import os
import sys

import boot_logging

boot_logging.configure()

import logging

_log = logging.getLogger("vein.main")

dll_paths = [
    r"C:/Program Files/IDS/ids_peak/generic_sdk/ipl/lib/x86_64",
    r"C:/Program Files/IDS/ids_peak/generic_sdk/api/lib/x86_64",  # IDS-DLLs
]

for p in dll_paths:
    os.add_dll_directory(p)

try:
    import mycam
except Exception as e:
    _log.warning("mycam import: %s", e)

from PyQt5 import QtCore, QtWidgets
from camera_app import CameraApp


def _qt_message_handler(msg_type, context, message):
    lg = logging.getLogger("vein.qt")
    if msg_type == QtCore.QtDebugMsg:
        lg.debug("%s", message)
    elif msg_type == QtCore.QtWarningMsg:
        lg.warning("%s", message)
    elif msg_type == QtCore.QtCriticalMsg:
        lg.error("%s", message)
    elif msg_type == QtCore.QtFatalMsg:
        lg.critical("%s", message)
    else:
        # QtInfoMsg / QtSystemMsg / newer types
        lg.info("%s", message)


def main():
    _log.info("boot: creating QApplication")
    app = QtWidgets.QApplication(sys.argv)
    QtCore.qInstallMessageHandler(_qt_message_handler)

    _log.info("boot: creating camera manager")
    manager = mycam.create_cam_manager()
    count = manager.get_cam_count()
    _log.info("boot: camera count=%s", count)
    if count < 2:
        QtWidgets.QMessageBox.critical(None, "Fehler", f"Es werden zwei Kameras benötigt (gefunden: {count}).")
        try:
            mycam.destroy_cam_manager(manager)
        except Exception:
            pass
        sys.exit(1)

    _log.info("boot: constructing CameraApp")
    window = CameraApp(cam_manager=manager)
    _log.info("boot: CameraApp constructed, showing window")
    window.show()

    _log.info("boot: entering event loop")
    rc = app.exec_()
    _log.info("boot: event loop exited with code %s", rc)
    sys.exit(rc)


if __name__ == "__main__":
    main()
