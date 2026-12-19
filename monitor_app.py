"""
Home Monitor - watches several cameras in different rooms and alerts when someone falls.

    python monitor_app.py                 # normal window
    python monitor_app.py --fullscreen    # kiosk mode (e.g. Jetson with its own screen)

Cameras, rooms and settings are added in the app and saved to data/monitor.json.
Alerts (photo + clip + history) are kept in data/alerts/ and data/alerts.db.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fullscreen", action="store_true", help="Start full screen")
    ap.add_argument("--config", help="Use another config file instead of data/monitor.json")
    args = ap.parse_args()

    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    from PySide6.QtWidgets import QApplication

    from monitor import app as ui
    from monitor.config import CONFIG_FILE, Config
    from monitor.engine import Monitor
    from monitor.events import AlertStore

    qapp = QApplication(sys.argv)
    qapp.setApplicationName("Home Monitor")
    ui.load_fonts()
    qapp.setStyleSheet(ui.stylesheet())

    config = Config(Path(args.config) if args.config else CONFIG_FILE)
    store = AlertStore()
    monitor = Monitor(config, store)
    win = ui.MainWindow(config, store, monitor)
    win.showFullScreen() if args.fullscreen else win.show()
    win.start_engine()
    return qapp.exec()


if __name__ == "__main__":
    sys.exit(main())
