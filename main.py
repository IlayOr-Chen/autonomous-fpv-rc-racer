"""Main application entry point for the Autonomous FPV RC Racer Dashboard.

Description:
    Launches the PyQt6 Tesla-style Autopilot Mission Control GUI supporting
    instant switching between the Multi-Theme FPV Simulator, Local Recorded FPV
    Videos in ``data/``, and Live WiFi RC Car (RTSP + 20 Hz UDP) operation.
"""

import sys

from PyQt6.QtWidgets import QApplication

from src.gui import MissionControlWindow


def main() -> int:
    """Create the QApplication, launch MissionControlWindow, and run event loop.

    Description:
        Initializes the PyQt6 desktop application and returns its exit status.

    Args:
        None.

    Returns:
        int: Process exit code returned by ``QApplication.exec()``.
    """
    app = QApplication(sys.argv)
    window = MissionControlWindow()
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
