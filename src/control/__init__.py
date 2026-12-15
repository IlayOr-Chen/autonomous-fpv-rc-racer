"""Autonomous and manual vehicle control package.

Description:
    Provides the Hybrid Stanley + Pure Pursuit racing steering controller,
    PID trim controller, Slow-In/Fast-Out 3-phase adaptive speed scheduler,
    4-state driving stability/recovery supervisor, unified AutopilotController,
    and typed command models.
"""

from src.control.autopilot import AutopilotController
from src.control.driving_engine import AutonomousEngineLoop, EngineDisplaySnapshot
from src.control.hybrid_controller import (
    HybridStanleyPurePursuitController,
    HybridSteeringOutput,
)
from src.control.latency_compensator import LatencyCompensator, PredictedPose
from src.control.models import ControlCommand, ManualInputState
from src.control.navigation_intent import NavigationIntentDecision, NavigationIntentVoter
from src.control.pid_controller import PIDSteeringController
from src.control.racing_line import RacingLinePlan, RacingLinePlanner
from src.control.speed_controller import AdaptiveSpeedController
from src.control.state_machine import DrivingStateMachine, StateMachineOutput
from src.control.turn_memory import BufferedTurn, TurnMemoryDecision, TurnMemoryPlanner

__all__ = [
    "AdaptiveSpeedController",
    "AutonomousEngineLoop",
    "AutopilotController",
    "BufferedTurn",
    "ControlCommand",
    "DrivingStateMachine",
    "EngineDisplaySnapshot",
    "HybridStanleyPurePursuitController",
    "HybridSteeringOutput",
    "LatencyCompensator",
    "ManualInputState",
    "NavigationIntentDecision",
    "NavigationIntentVoter",
    "PIDSteeringController",
    "PredictedPose",
    "RacingLinePlan",
    "RacingLinePlanner",
    "StateMachineOutput",
    "TurnMemoryDecision",
    "TurnMemoryPlanner",
]
