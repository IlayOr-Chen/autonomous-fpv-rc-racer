"""Top-level package for the Autonomous FPV RC Racer framework.

Description:
    Groups all core runtime modules of the autonomous racing stack,
    including centralized configuration, hardware communication,
    color-agnostic computer vision, PID and adaptive speed control,
    interactive FPV simulation, race recording, and the mission control GUI.
"""

__all__ = [
    "config",
    "control",
    "gui",
    "hardware",
    "recorder",
    "simulation",
    "vision",
]
