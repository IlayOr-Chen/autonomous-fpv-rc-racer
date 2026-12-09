"""Autonomous and manual vehicle control package.

Description:
    Provides the Hybrid Stanley + Pure Pursuit racing steering controller,
    PID trim controller, Slow-In/Fast-Out 3-phase adaptive speed scheduler,
    4-state driving stability/recovery supervisor, unified AutopilotController,
    and typed command models.
"""

from src.control.autopilot import AutopilotController
from src.control.hybrid_controller import (
    HybridStanleyPurePursuitController,
    HybridSteeringOutput,
)
from src.control.models import ControlCommand, ManualInputState
from src.control.pid_controller import PIDSteeringController
from src.control.speed_controller import AdaptiveSpeedController
from src.control.state_machine import DrivingStateMachine, StateMachineOutput

__all__ = [
    "AdaptiveSpeedController",
    "AutopilotController",
    "ControlCommand",
    "DrivingStateMachine",
    "HybridStanleyPurePursuitController",
    "HybridSteeringOutput",
    "ManualInputState",
    "PIDSteeringController",
    "StateMachineOutput",
]
