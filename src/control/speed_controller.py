"""Adaptive straightaway/corner speed scheduler outputting 0-100% speed.

Description:
    Maximizes lap speed on straightaways while automatically decelerating for
    sharp 90-degree turns, U-turn hairpins, high lateral tracking error, or
    temporary blind-corner occlusion. Never commands reverse in autonomous mode.
"""

import math
from typing import Optional

from src.config import TunableProfile, settings


class AdaptiveSpeedController:
    """Computes safe, lap-maximizing forward throttle in [0.0, 100.0]%.

    Description:
        Interpolates smoothly between ``max_straight_speed_pct`` and
        ``min_curve_speed_pct`` based on weighted lateral error and road
        curvature demand, scaling down further when relying on turn memory.

    Args:
        profile (Optional[TunableProfile]): Active straight/curve speed limits.
    """

    def __init__(self, profile: Optional[TunableProfile] = None) -> None:
        """Initialize adaptive speed scheduler with configured speed envelope.

        Description:
            Stores the active ``TunableProfile`` governing straightaway top
            speed and cornering minimum speed.

        Args:
            profile (Optional[TunableProfile]): Optional initial profile.

        Returns:
            None.
        """
        self._profile: TunableProfile = profile if profile is not None else TunableProfile()

    def update_profile(self, profile: TunableProfile) -> None:
        """Apply updated speed limits from GUI sliders or JSON config.

        Description:
            Updates ``max_straight_speed_pct`` and ``min_curve_speed_pct`` live.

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
    ) -> float:
        """Compute adaptive forward speed percentage strictly within [0.0, 100.0]%.

        Description:
            Combines normalized ``|lateral_error|`` and ``|curvature|`` into a
            cornering demand factor in [0.0, 1.0]. High straightaway confidence
            targets ``max_straight_speed_pct``; sharp hairpins reduce speed to
            ``min_curve_speed_pct``; turn-memory fallback applies an extra
            safety factor; total loss of lane tracking commands stop (0%).

        Args:
            lateral_error (float): Normalized lateral error in [-1.0, 1.0].
            curvature (float): Normalized signed road curvature in [-1.0, 1.0].
            lane_detected (bool): True if lane markings were actively locked.
            using_turn_memory (bool): True if steering from blind turn memory.

        Returns:
            float: Safe autonomous forward speed percentage in [0.0, 100.0].
        """
        if not lane_detected and not using_turn_memory:
            return settings.LOST_LANE_SPEED_PCT

        raw_err = float(lateral_error)
        raw_curv = float(curvature)
        err_mag = 1.0 if not math.isfinite(raw_err) else min(1.0, abs(raw_err))
        curv_mag = 1.0 if not math.isfinite(raw_curv) else min(1.0, abs(raw_curv))

        demand = min(
            1.0,
            settings.SPEED_ERROR_WEIGHT * err_mag
            + settings.SPEED_CURVATURE_WEIGHT * curv_mag,
        )
        max_spd = self._profile.max_straight_speed_pct
        min_spd = self._profile.min_curve_speed_pct
        target_speed = max_spd - demand * (max_spd - min_spd)

        if not lane_detected and using_turn_memory:
            target_speed *= settings.LOW_CONFIDENCE_SPEED_FACTOR

        return max(
            settings.SPEED_PERCENT_MIN,
            min(settings.SPEED_PERCENT_MAX, float(target_speed)),
        )
