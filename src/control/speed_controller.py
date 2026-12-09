"""Slow-In, Fast-Out 3-phase adaptive racing speed scheduler.

Description:
    Implements a true 3-phase autonomous racing speed profile dynamically
    scaled around the operator's Master ``DRIVE SPEED`` / ``target_cruise_speed_pct``:
      1. ``BRAKE_ENTRY``: Proactively decelerates toward ``min_curve_speed_pct``
         BEFORE entering a corner whenever upper-ROI ``|far_slope|`` or
         ``|curvature_delta|`` spikes.
      2. ``APEX_ACCEL``: Accelerates smoothly back toward cruise/straightaway
         speed right from the apex once lookahead dashes straighten out
         (``|far_slope| < |near_slope|``) and cross-track error is safe.
      3. ``STRAIGHT``: Runs at full Master Speed / ``max_straight_speed_pct``
         on straightaways to maximize laps per minute.
"""

import math
from typing import Optional, Tuple

from src.config import TunableProfile, settings


class AdaptiveSpeedController:
    """Computes Slow-In, Fast-Out forward throttle in [0.0, 100.0]% + corner phase.

    Description:
        Classifies each frame into ``STRAIGHT``, ``BRAKE_ENTRY``, or
        ``APEX_ACCEL`` using dashed-line ``near_slope``, ``far_slope``,
        ``curvature_delta``, and ``lateral_error``, while proportionally
        respecting the Master Drive Speed envelope.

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
        self._last_corner_phase: str = settings.CORNER_PHASE_STRAIGHT

    @property
    def last_corner_phase(self) -> str:
        """Return the most recently evaluated racing corner phase string.

        Description:
            Exposes ``STRAIGHT``, ``BRAKE_ENTRY``, or ``APEX_ACCEL`` for HUD
            display and verification tests.

        Args:
            None.

        Returns:
            str: Most recent cornering phase identifier.
        """
        return self._last_corner_phase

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
        near_slope: float = 0.0,
        far_slope: float = 0.0,
        curvature_delta: float = 0.0,
    ) -> float:
        """Compute Slow-In, Fast-Out forward speed percentage strictly in [0.0, 100.0]%.

        Description:
            Convenience wrapper around ``compute_with_phase`` returning only
            the scalar speed percentage while updating ``last_corner_phase``.

        Args:
            lateral_error (float): Normalized lateral error in [-1.0, 1.0].
            curvature (float): Normalized signed road curvature in [-1.0, 1.0].
            lane_detected (bool): True if lane markings were actively locked.
            using_turn_memory (bool): True if steering from blind turn memory.
            slope_rate (float): Magnitude of curvature/slope rate of change per second.
            near_slope (float): Near-field dashed-line heading angle ``psi_near`` (rad).
            far_slope (float): Far-field dashed-line heading angle ``psi_far`` (rad).
            curvature_delta (float): Heading change ``psi_far - psi_near`` (rad).

        Returns:
            float: Safe autonomous forward speed percentage in [0.0, 100.0].
        """
        speed_pct, _ = self.compute_with_phase(
            lateral_error=lateral_error,
            curvature=curvature,
            lane_detected=lane_detected,
            using_turn_memory=using_turn_memory,
            slope_rate=slope_rate,
            near_slope=near_slope,
            far_slope=far_slope,
            curvature_delta=curvature_delta,
        )
        return speed_pct

    def compute_with_phase(
        self,
        lateral_error: float,
        curvature: float,
        lane_detected: bool = True,
        using_turn_memory: bool = False,
        slope_rate: float = 0.0,
        near_slope: float = 0.0,
        far_slope: float = 0.0,
        curvature_delta: float = 0.0,
    ) -> Tuple[float, str]:
        """Compute Slow-In, Fast-Out speed percentage AND active racing corner phase.

        Description:
            Evaluates the 3-phase racing speed scheduler:
              - ``BRAKE_ENTRY``: Upper-ROI ``|far_slope|`` or ``|curvature_delta|``
                spikes before corner entry -> brake proactively toward
                ``min_curve_speed_pct``.
              - ``APEX_ACCEL``: Past apex (``|far_slope| < |near_slope| * ratio``)
                with safe cross-track error -> ramp speed smoothly back up
                toward ``target_cruise_speed_pct`` / ``max_straight_speed_pct``.
              - ``STRAIGHT``: Small near and far slopes with locked lane ->
                cruise cleanly at full Master straightaway speed.

        Args:
            lateral_error (float): Normalized lateral error in [-1.0, 1.0].
            curvature (float): Normalized signed road curvature in [-1.0, 1.0].
            lane_detected (bool): True if lane markings were actively locked.
            using_turn_memory (bool): True if steering from blind turn memory.
            slope_rate (float): Magnitude of curvature/slope rate of change per second.
            near_slope (float): Near-field dashed-line heading angle ``psi_near`` (rad).
            far_slope (float): Far-field dashed-line heading angle ``psi_far`` (rad).
            curvature_delta (float): Heading change ``psi_far - psi_near`` (rad).

        Returns:
            Tuple[float, str]: ``(speed_pct, corner_phase)``.
        """
        if not lane_detected and not using_turn_memory:
            self._last_corner_phase = settings.CORNER_PHASE_BRAKE_ENTRY
            return (settings.LOST_LANE_SPEED_PCT, self._last_corner_phase)

        raw_err = float(lateral_error)
        raw_curv = float(curvature)
        raw_rate = float(slope_rate)
        raw_near = float(near_slope)
        raw_far = float(far_slope)
        raw_delta = float(curvature_delta)

        err_mag = 1.0 if not math.isfinite(raw_err) else min(1.0, abs(raw_err))
        curv_mag = 1.0 if not math.isfinite(raw_curv) else min(1.0, abs(raw_curv))
        rate_mag = (
            1.0
            if not math.isfinite(raw_rate)
            else min(1.0, abs(raw_rate) / settings.SPEED_SLOPE_RATE_NORMALIZER)
        )
        abs_near = 0.0 if not math.isfinite(raw_near) else abs(raw_near)
        abs_far = 0.0 if not math.isfinite(raw_far) else abs(raw_far)
        abs_delta = 0.0 if not math.isfinite(raw_delta) else abs(raw_delta)

        # Master Speed scaled speed envelope
        cruise_top = min(
            settings.SPEED_PERCENT_MAX,
            self._profile.target_cruise_speed_pct * settings.CRUISE_STRAIGHT_BOOST_FACTOR,
        )
        effective_max_spd = min(self._profile.max_straight_speed_pct, cruise_top)
        effective_min_spd = min(effective_max_spd, self._profile.min_curve_speed_pct)
        effective_cruise_spd = min(
            effective_max_spd,
            max(effective_min_spd, self._profile.target_cruise_speed_pct),
        )

        # Baseline weighted error + curvature demand
        base_demand = (
            settings.SPEED_ERROR_WEIGHT * err_mag
            + settings.SPEED_CURVATURE_WEIGHT * curv_mag
        ) / max(
            settings.EPSILON_SAFE_DIV,
            settings.SPEED_ERROR_WEIGHT + settings.SPEED_CURVATURE_WEIGHT,
        )
        has_slope_signals = (abs_near > 0.0) or (abs_far > 0.0) or (abs_delta > 0.0)

        # 3-Phase Slow-In / Fast-Out classification
        is_apex_accel = (
            has_slope_signals
            and lane_detected
            and abs_near >= settings.APEX_MIN_NEAR_SLOPE_RAD
            and abs_far < abs_near * settings.APEX_STRAIGHTENING_RATIO
            and err_mag <= settings.APEX_MAX_LATERAL_ERROR
        )
        slope_brake_trigger = (
            abs_far >= settings.BRAKE_ENTRY_FAR_SLOPE_RAD
            or abs_delta >= settings.BRAKE_ENTRY_CURV_DELTA_RAD
        )
        is_brake_entry = (not is_apex_accel) and (
            slope_brake_trigger or curv_mag >= settings.BRAKE_ENTRY_CURVATURE_THRESHOLD
        )

        if is_apex_accel:
            phase = settings.CORNER_PHASE_APEX_ACCEL
            straighten = max(
                0.0,
                min(1.0, 1.0 - abs_far / max(settings.EPSILON_SAFE_DIV, abs_near)),
            )
            apex_frac = settings.APEX_ACCEL_MIN_FRACTION + (
                settings.APEX_ACCEL_MAX_FRACTION - settings.APEX_ACCEL_MIN_FRACTION
            ) * straighten
            apex_target = effective_min_spd + apex_frac * (
                effective_cruise_spd - effective_min_spd
            )
            # Keep smooth exit control if slight lateral offset remains
            err_trim = 1.0 - (
                settings.SPEED_ERROR_WEIGHT
                * (err_mag / max(settings.EPSILON_SAFE_DIV, settings.APEX_MAX_LATERAL_ERROR))
                * settings.APEX_ERROR_TRIM_WEIGHT
            )
            target_speed = max(effective_min_spd, apex_target * err_trim)
        elif is_brake_entry:
            phase = settings.CORNER_PHASE_BRAKE_ENTRY
            if slope_brake_trigger:
                far_sev = min(1.0, abs_far / settings.BRAKE_ENTRY_MAX_SLOPE_RAD)
                delta_sev = min(1.0, abs_delta / settings.BRAKE_ENTRY_MAX_DELTA_RAD)
                demand = min(
                    1.0,
                    max(
                        settings.BRAKE_ENTRY_DEMAND_FLOOR,
                        base_demand,
                        far_sev,
                        delta_sev,
                    )
                    + settings.SPEED_SLOPE_RATE_WEIGHT * rate_mag,
                )
            else:
                demand = min(1.0, base_demand + settings.SPEED_SLOPE_RATE_WEIGHT * rate_mag)
            target_speed = effective_max_spd - demand * (effective_max_spd - effective_min_spd)
        else:
            phase = settings.CORNER_PHASE_STRAIGHT
            demand = min(1.0, base_demand + settings.SPEED_SLOPE_RATE_WEIGHT * rate_mag)
            target_speed = effective_max_spd - demand * (effective_max_spd - effective_min_spd)

        if not lane_detected and using_turn_memory:
            target_speed *= settings.LOW_CONFIDENCE_SPEED_FACTOR

        self._last_corner_phase = phase
        clamped_speed = max(
            settings.SPEED_PERCENT_MIN,
            min(settings.SPEED_PERCENT_MAX, float(target_speed)),
        )
        return (clamped_speed, phase)
