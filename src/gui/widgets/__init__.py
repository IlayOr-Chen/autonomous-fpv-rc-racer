"""Custom PyQt6 dashboard widgets for the Tesla Autopilot Mission Control GUI.

Description:
    Groups the animated rotating steering wheel + speedometer gauge, race
    telemetry/status panel, 2D mini-map display, and live parameter tuning panel.
"""

from src.gui.widgets.minimap_widget import MiniMapWidget
from src.gui.widgets.steering_wheel import SteeringWheelGaugeWidget
from src.gui.widgets.telemetry_panel import TelemetryPanel
from src.gui.widgets.tuning_panel import TuningPanel

__all__ = [
    "MiniMapWidget",
    "SteeringWheelGaugeWidget",
    "TelemetryPanel",
    "TuningPanel",
]
