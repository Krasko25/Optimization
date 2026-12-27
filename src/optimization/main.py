"""Запуск настольного приложения Optimization."""

import sys

from PySide6.QtWidgets import QApplication

from optimization.gui.windows.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Optimization")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
