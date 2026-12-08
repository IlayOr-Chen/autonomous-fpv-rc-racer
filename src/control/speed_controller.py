"""Adaptive straightaway/corner speed scheduler driven by Target Cruise Speed.

Description:
    Scales vehicle throttle dynamically around the operator's configurable
    ``target_cruise_speed_pct``: accelerates cleanly toward cruise/max speed on
    straightaways to maximize laps per minute while smoothly decelerating into
    sharp 90-degree turns, U-turn hairpins, rapid slope-rate transitions, or
    temporary blind-corner occlusion. Never commands reverse during normal
    forward driving.
"""

import math
from typing import Optional

from src.config import TunableProfile, settings


class AdaptiveSpeedController:
    """Computes safe, lap-maximizing forward throttle in [0.0, 100.0]%.

    Description:
        Interpolates smoothly between the effective straightaway target derived
        from ``target_cruise_speed_pct`` / ``max_straight_speed_pct`` and
        ``min_curve_speed_pct`` using weighted lateral error, road curvature,
        and curvature rate-of-change demand.

    Args:
        profile (Optional[TunableProfile]): Active cruise, straight, and curve speed limits.
    """

    def __init__(self, profile: Optional[TunableProfile] = None) -> None:
        """Initialize adaptive speed scheduler with configured speed envelope.

        Description:
            Stores the active ``TunableProfile`` governing target cruise speed,
            straightaway top speed, and cornering minimum speed.

        Args:
            profile (Optional[TunableProfile]): Optional initial profile.

        Returns:
            None.
        """
        self._profile: TunableProfile = profile if profile is not None else TunableProfile()

    def update_profile(self, profile: TunableProfile) -> None:
        """Apply updated speed limits from GUI sliders or JSON config.

        Description:
            Updates ``target_cruise_speed_pct``, ``max_straight_speed_pct``,
            and ``min_curve_speed_pct`` live on the next frame.

        Args:
            profile (TunableProfile): Validated tunable parameter profile.

        Returns:
            None.
        """
        self._profile = profile

    def compute(
        self,
        lateral_error: float,
        curvature: float,
        lane_detected: bool = True,
        using_turn_memory: bool = False,
        slope_rate: float = 0.0,
    ) -> float:
        """Compute adaptive forward speed percentage strictly within [0.0, 100.0]%.

        Description:
            Combines normalized ``|lateral_error|``, ``|curvature|``, and
            ``|slope_rate|`` into a cornering demand factor in [0.0, 1.0].
            Straightaways target ``min(max_straight_speed_pct,
            target_cruise_speed_pct * CRUISE_STRAIGHT_BOOST_FACTOR)``; sharp
            hairpins decelerate smoothly to ``min_curve_speed_pct``; turn-memory
            fallback applies an extra safety factor; total lane loss stops (0%).

        Args:
            lateral_error (float): Normalized lateral error in [-1.0, 1.0].
            curvature (float): Normalized signed road curvature in [-1.0, 1.0].
            lane_detected (bool): True if lane markings were actively locked.
            using_turn_memory (bool): True if steering from blind turn memory.
            slope_rate (float): Magnitude of curvature/slope rate of change per second.

        Returns:
            float: Safe autonomous forward speed percentage in [0.0, 100.0].
        """
        if not lane_detected and not using_turn_memory:
            return settings.LOST_LANE_SPEED_PCT

        raw_err = float(lateral_error)
        raw_curv = float(curvature)
        raw_rate = float(slope_rate)
        err_mag = 1.0 if not math.isfinite(raw_err) else min(1.0, abs(raw_err))
        curv_mag = 1.0 if not math.isfinite(raw_curv) else min(1.0, abs(raw_curv))
        rate_mag = (
            1.0
            if not math.isfinite(raw_rate)
            else min(1.0, abs(raw_rate) / settings.SPEED_SLOPE_RATE_NORMALIZER)
        )

        # Normalize error+curvature weights so (err=1, curv=1) always reaches min_curve_speed_pct
        base_demand = (
            settings.SPEED_ERROR_WEIGHT * err_mag
            + settings.SPEED_CURVATURE_WEIGHT * curv_mag
        ) / max(
            settings.EPSILON_SAFE_DIV,
            settings.SPEED_ERROR_WEIGHT + settings.SPEED_CURVATURE_WEIGHT,
        )
        demand = min(
            1.0,
            base_demand + settings.SPEED_SLOPE_RATE_WEIGHT * rate_mag,
        )

        cruise_top = min(
            settings.SPEED_PERCENT_MAX,
            self._profile.target_cruise_speed_pct * settings.CRUISE_STRAIGHT_BOOST_FACTOR,
        )
        effective_max_spd = min(self._profile.max_straight_speed_pct, cruise_top)
        effective_min_spd = min(effective_max_spd, self._profile.min_curve_speed_pct)

        target_speed = effective_max_spd - demand * (effective_max_spd - effective_min_spd)

        if not lane_detected and using_turn_memory:
            target_speed *= settings.LOW_CONFIDENCE_SPEED_FACTOR

        return max(
            settings.SPEED_PERCENT_MIN,
            min(settings.SPEED_PERCENT_MAX, float(target_speed)),
        )
