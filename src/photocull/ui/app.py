"""Application entry point: `python -m photocull [folder]`."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from photocull.ui.main_window import MainWindow
from photocull.ui.theme import apply_theme


def main() -> int:
    app = QApplication(sys.argv)
    apply_theme(app)
    window = MainWindow()
    window.show()
    args = app.arguments()[1:]
    if args and Path(args[0]).is_dir():
        window.open_folder(Path(args[0]))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
