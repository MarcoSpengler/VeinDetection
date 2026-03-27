# flake8: noqa
import faulthandler
import logging
import os
import sys
import traceback

dll_paths = [
    r"C:/Program Files/IDS/ids_peak/generic_sdk/ipl/lib/x86_64",
    r"C:/Program Files/IDS/ids_peak/generic_sdk/api/lib/x86_64",  # IDS-DLLs
]

for p in dll_paths:
    os.add_dll_directory(p)

try:
    import mycam
except Exception as e:
    print(e, file=sys.stderr)

from PyQt5 import QtWidgets
from camera_app import CameraApp

_log = logging.getLogger("vein.main")


def _configure_logging() -> None:
    if logging.root.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(threadName)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )


def main():
    try:
        faulthandler.enable(all_threads=True)
    except Exception:
        pass
    _configure_logging()

    app = QtWidgets.QApplication(sys.argv)

    manager = None
    try:
        manager = mycam.create_cam_manager()
        count = manager.get_cam_count()
        if count < 2:
            _log.error("Need two cameras, found %s", count)
            print(f"[vein] Need two cameras, found {count}.", file=sys.stderr)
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
        _log.exception("IDS camera init failed (RuntimeError)")
        print("[vein] IDS camera init failed (RuntimeError):", e, file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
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
    except Exception:
        _log.exception("Unexpected error during camera / app startup")
        print("[vein] Unexpected error during startup (see stderr for traceback).", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        QtWidgets.QMessageBox.critical(
            None,
            "Fehler",
            "Unerwarteter Fehler beim Start. Details stehen im Terminal (stderr).\n\n"
            "Siehe Log für die vollständige Fehlermeldung.",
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
