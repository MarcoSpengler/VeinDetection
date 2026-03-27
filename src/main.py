# flake8: noqa
import os
import sys

dll_paths = [
    r"C:/Program Files/IDS/ids_peak/generic_sdk/ipl/lib/x86_64",
    r"C:/Program Files/IDS/ids_peak/generic_sdk/api/lib/x86_64",  # IDS-DLLs
]

for p in dll_paths:
    os.add_dll_directory(p)

try:
    import mycam
except Exception as e:
    print(e)

from PyQt5 import QtWidgets
from camera_app import CameraApp


def main():
    app = QtWidgets.QApplication(sys.argv)

    manager = None
    try:
        manager = mycam.create_cam_manager()
        count = manager.get_cam_count()
        if count < 2:
            QtWidgets.QMessageBox.critical(
                None, "Fehler", f"Es werden zwei Kameras benötigt (gefunden: {count})."
            )
            try:
                mycam.destroy_cam_manager(manager)
            except Exception:
                pass
            sys.exit(1)

        window = CameraApp(cam_manager=manager)
    except RuntimeError as e:
        QtWidgets.QMessageBox.critical(
            None,
            "Kamera",
            "IDS-Kamera konnte nicht initialisiert werden "
            "(CamManager, Gerätezahl oder Öffnen der Geräte).\n\n"
            f"{e}",
        )
        if manager is not None:
            try:
                mycam.destroy_cam_manager(manager)
            except Exception:
                pass
        sys.exit(1)

    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
