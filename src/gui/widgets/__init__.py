"""Reusable Tesla-style PyQt6 dashboard widgets for Mission Control.

Description:
    Exports the custom QPainter steering wheel + speedometer card, 2D mini-map
    viewer, race telemetry panel, Master Drive Speed control card (Tab 1),
    and Advanced Engineering Tuning panel (Tab 2).
"""

from src.gui.widgets.minimap_widget import MiniMapWidget
from src.gui.widgets.steering_wheel import SteeringWheelGaugeWidget
from src.gui.widgets.telemetry_panel import TelemetryPanel
from src.gui.widgets.tuning_panel import (
    MasterSpeedPanel,
    TuningPanel,
    compute_master_scaled_speeds,
)

__all__ = [
    "MasterSpeedPanel",
    "MiniMapWidget",
    "SteeringWheelGaugeWidget",
    "TelemetryPanel",
    "TuningPanel",
    "compute_master_scaled_speeds",
]
