"""
Boot-time logging: configure once from main, use ``logging.getLogger("vein.<module>")`` elsewhere.
"""

from __future__ import annotations

import faulthandler
import logging
import sys


def configure() -> None:
    """
    Root config + stderr handler. Safe to call once at process start.

    Includes thread name to correlate GUI vs worker threads. Installs
    :func:`sys.excepthook` so uncaught exceptions are logged with traceback.
    """
    if getattr(configure, "_done", False):
        return
    try:
        faulthandler.enable(all_threads=True)
    except Exception:
        pass
    fmt = "%(asctime)s [%(levelname)s] %(threadName)s %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        root.addHandler(h)
    else:
        for h in root.handlers:
            h.setFormatter(logging.Formatter(fmt, datefmt=datefmt))

    def _excepthook(exc_type, exc, tb):
        logging.getLogger("vein").critical("Uncaught exception — process will exit", exc_info=(exc_type, exc, tb))
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = _excepthook
    configure._done = True
