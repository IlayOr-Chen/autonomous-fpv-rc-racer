"""PID plus curvature feedforward steering controller outputting 0-100% wheel.

Description:
    Computes smooth, responsive steering commands centered at 50% (0% full
    left, 100% full right) by combining proportional, anti-windup integral,
    filtered derivative, and road-curvature feedforward terms.
"""

import math
from typing import Optional, Tuple

from src.config import TunableProfile, settings


class PIDSteeringController:
    """Closed-loop PID + curvature feedforward steering controller.

    Description:
        Translates normalized ``lateral_error`` and ``curvature`` signals from
        ``SlopeAnalyzer`` (each in [-1.0, 1.0]) into a strictly clamped
        ``wheel_pct`` in [0.0, 100.0]%.

    Args:
        profile (Optional[TunableProfile]): Active PID and feedforward gains.
    """

    def __init__(self, profile: Optional[TunableProfile] = None) -> None:
        """Initialize PID controller gains and internal temporal memory.

        Description:
            Starts with zeroed integral accumulator and uninitialized previous
            error so the very first frame never suffers a derivative spike.

        Args:
            profile (Optional[TunableProfile]): Initial tunable profile.

        Returns:
            None.
        """
        self._profile: TunableProfile = profile if profile is not None else TunableProfile()
        self._integral: float = 0.0
        self._prev_error: Optional[float] = None
        self._filtered_derivative: float = 0.0

    @property
    def integral_state(self) -> float:
        """Return the current clamped integral accumulator value.

        Description:
            Exposed for telemetry diagnostics and anti-windup verification tests.

        Args:
            None.

        Returns:
            float: Current integral error sum.
        """
        return self._integral

    def update_profile(self, profile: TunableProfile) -> None:
        """Update live PID and curvature feedforward gains from GUI or config.

        Description:
            Applies new gains immediately without disrupting ongoing steering
            continuity.

        Args:
            profile (TunableProfile): Validated tunable parameter profile.

        Returns:
            None.
        """
        self._profile = profile

    def reset(self) -> None:
        """Clear integral accumulator and derivative history.

        Description:
            Called on mode switch, emergency stop, or simulation/video reset to
            prevent stale integral windup from biasing new runs.

        Args:
            None.

        Returns:
            None.
        """
        self._integral = 0.0
        self._prev_error = None
        self._filtered_derivative = 0.0

    def compute(
        self,
        lateral_error: float,
        curvature: float,
        dt: float,
    ) -> Tuple[float, float, float, float, float]:
        """Compute steering percentage and individual PID/feedforward terms.

        Description:
            Clamps ``dt`` to safe bounds, integrates error with anti-windup
            clamping, computes low-pass filtered derivative, adds curvature
            feedforward, centers around 50.0%, and clamps to [0.0, 100.0]%.

        Args:
            lateral_error (float): Normalized horizontal target offset in [-1.0, 1.0].
            curvature (float): Normalized signed upcoming curvature in [-1.0, 1.0].
            dt (float): Elapsed time since last control update in seconds.

        Returns:
            Tuple[float, float, float, float, float]:
                ``(wheel_pct, p_term, i_term, d_term, ff_term)``.
        """
        raw_dt = float(dt)
        safe_dt = (
            settings.PID_MIN_DT_SEC
            if not math.isfinite(raw_dt)
            else max(settings.PID_MIN_DT_SEC, min(settings.PID_MAX_DT_SEC, raw_dt))
        )
        raw_err = float(lateral_error)
        err = 0.0 if not math.isfinite(raw_err) else max(-1.0, min(1.0, raw_err))
        raw_curv = float(curvature)
        curv = 0.0 if not math.isfinite(raw_curv) else max(-1.0, min(1.0, raw_curv))

        # Proportional term
        p_term = self._profile.pid_kp * err

        # Integral term with symmetric anti-windup clamping
        self._integral = max(
            -settings.PID_INTEGRAL_CLAMP,
            min(settings.PID_INTEGRAL_CLAMP, self._integral + err * safe_dt),
        )
        i_term = self._profile.pid_ki * self._integral

        # Filtered derivative term (zero on initial step after reset)
        if self._prev_error is None:
            raw_deriv = 0.0
        else:
            raw_deriv = (err - self._prev_error) / safe_dt
        self._prev_error = err

        alpha = settings.PID_DERIVATIVE_FILTER_ALPHA
        self._filtered_derivative = (
            (1.0 - alpha) * self._filtered_derivative + alpha * raw_deriv
        )
        d_term = self._profile.pid_kd * self._filtered_derivative

        # Upcoming road curvature / slope feedforward term
        ff_term = self._profile.curvature_ff_gain * curv

        raw_wheel = settings.WHEEL_PERCENT_CENTER + p_term + i_term + d_term + ff_term
        wheel_pct = max(
            settings.WHEEL_PERCENT_MIN,
            min(settings.WHEEL_PERCENT_MAX, raw_wheel),
        )
        return (wheel_pct, p_term, i_term, d_term, ff_term)
