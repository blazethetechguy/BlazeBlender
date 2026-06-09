import sys
import argparse
import logging
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from blazemask.ui.main_window import MainWindow
from blazemask.ui.styles import apply_dark_theme

def main():
    parser = argparse.ArgumentParser(description="BlazeMask - Video Object Selection and Masking")
    parser.add_argument("--video", type=str, help="Path to initial video to load.")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.")
    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(level=log_level, format="%(levelname)s: %(message)s")

    app = QApplication(sys.argv)
    apply_dark_theme(app)

    video_path = Path(args.video) if args.video else None

    window = MainWindow(video_path)
    window.show()

    sys.exit(app.exec())

if __name__ == "__main__":
    main()
