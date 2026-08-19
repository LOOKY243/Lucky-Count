"""Blackjack card counter — entry point.

    python main.py

Watches a region of your screen, recognises the rank of every card that comes
out, keeps a running and true count for the deck size you select, and tells you
what to bet.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

REQUIRED = [
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("mss", "mss"),
    ("PIL", "pillow"),
    ("PyQt6.QtWidgets", "PyQt6"),
]


def check_dependencies() -> list:
    missing = []
    for module, package in REQUIRED:
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    return missing


def main() -> int:
    missing = check_dependencies()
    if missing:
        print("Missing dependencies:", ", ".join(missing))
        print("Install them with:\n    pip install " + " ".join(missing))
        return 1

    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QGuiApplication
    from PyQt6.QtWidgets import QApplication

    from counter.config import AppConfig, DATA_DIR
    from counter.env import load_dotenv
    from ui.main_window import MainWindow

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Load .env before anything reads the environment, so a key in the file is
    # available to the reader. Real environment variables still win.
    dotenv = load_dotenv()
    if dotenv.get("GEMINI_API_KEY"):
        print("Gemini API key loaded from .env")

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    app = QApplication(sys.argv)
    app.setApplicationName("Blackjack Card Counter")

    cfg = AppConfig.load()
    window = MainWindow(cfg)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
