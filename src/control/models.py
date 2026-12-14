"""Typed data models for autonomous and manual vehicle control commands.

Description:
    Defines ``ControlCommand`` (normalized steering/speed output with PID term
    diagnostics) and ``ManualInputState`` (keyboard driving input container for
    W/A/S/D and Arrow keys).
"""

from dataclasses import dataclass
from typing import Optional

from src.config import settings


@dataclass(frozen=True)
class ControlCommand:
    """Normalized steering and throttle command produced by the control loop.

    Description:
        Represents a single control decision sent to any ``CarInterface``
        implementation (real UDP RC car or FPV simulator) and logged to CSV.

    Args:
        wheel_pct (float): Steering percentage in [0.0, 100.0] (50% straight,
            <50% left, >50% right).
        speed_pct (float): Speed percentage in [0.0, 100.0] during autonomous
            mode (or [-100.0, 100.0] in manual mode when reverse is pressed).
        mode (str): Active mode string (``AUTONOMOUS``, ``MANUAL``, or ``STOPPED``).
        emergency_stop (bool): True when emergency stop is latched.
        allow_reverse (bool): True only when manual reverse is intentionally requested.
        p_term (float): Proportional steering contribution (diagnostics).
        i_term (float): Integral steering contribution (diagnostics).
        d_term (float): Derivative steering contribution (diagnostics).
        ff_term (float): Curvature/slope feedforward steering contribution.
        drive_state (str): Active autonomous driving state machine state
            (``NORMAL_DRIVE``, ``STABILIZE``, ``RECOVERY_REVERSE``, or ``REACQUIRE``).
        corner_phase (str): Active Slow-In/Fast-Out cornering phase
            (``STRAIGHT``, ``BRAKE_ENTRY``, ``APEX_ACCEL``, or ``REVERSE_RECOVERY``).
    """

    wheel_pct: float
    speed_pct: float
    mode: str = settings.MODE_AUTONOMOUS
    emergency_stop: bool = False
    allow_reverse: bool = False
    p_term: float = 0.0
    i_term: float = 0.0
    d_term: float = 0.0
    ff_term: float = 0.0
    drive_state: str = settings.DRIVE_STATE_NORMAL
    corner_phase: str = settings.CORNER_PHASE_STRAIGHT
    speed_state: str = settings.SPEED_STATE_STRAIGHT
    upcoming_turn_label: str = ""
    turn_memory_active: bool = False
    control_tier: str = settings.CONTROL_TIER_DASHED_TRACK
    nav_intent: str = settings.NAV_INTENT_STRAIGHT
    nav_committed: bool = False
    nav_confidence: float = 1.0


@dataclass
class ManualInputState:
    """Boolean keyboard state for manual driving via WASD or Arrow keys.

    Description:
        Decouples GUI key-press events from steering/throttle computation so
        both Simulation and Live RC Car share identical manual handling.

    Args:
        forward (bool): True while W or Up Arrow is held.
        backward (bool): True while S or Down Arrow is held.
        left (bool): True while A or Left Arrow is held.
        right (bool): True while D or Right Arrow is held.
    """

    forward: bool = False
    backward: bool = False
    left: bool = False
    right: bool = False
    speed_override_pct: Optional[float] = None
