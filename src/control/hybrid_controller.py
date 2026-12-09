"""Hybrid Stanley + Pure Pursuit autonomous racing lateral controller.

Description:
    Combines two industry-standard autonomous racing steering laws (used in
    DARPA Grand Challenge and F1TENTH racing) to eliminate corner understeer:
      1. **Stanley Steering Law**: Aligns vehicle heading directly to the
         dashed center-line slopes (``near_slope`` blended with ``far_slope``)
         plus nonlinear speed-normalized cross-track correction
         ``atan(k_e * e_ct / (v + k_soft))``.
      2. **Pure Pursuit Geometric Arc Law**: Tracks a speed-adaptive lookahead
         point ``L_d(v)`` along the ground-projected dashed center line via
         ``atan(2 * L * sin(alpha) / L_d)``.
    Blends both steering angles cleanly and maps to ``wheel_pct`` in
    ``[0.0, 100.0]%`` with full steering lock authority on tight corners.
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from src.config import TunableProfile, settings


@dataclass(frozen=True)
class HybridSteeringOutput:
    """Detailed steering breakdown emitted by ``HybridStanleyPurePursuitController``.

    Description:
        Provides the final clamped ``wheel_pct`` [0.0, 100.0]% together with
        exact Stanley, Pure Pursuit, heading-error, cross-track, and lookahead
        diagnostics for telemetry and unit testing.

    Args:
        wheel_pct (float): Commanded steering percentage in [0.0, 100.0]%.
        stanley_rad (float): Stanley steering contribution in radians.
        pure_pursuit_rad (float): Pure Pursuit arc steering contribution in radians.
        blended_rad (float): Fused steering angle before saturation (radians).
        heading_error_rad (float): Blended dashed-line heading error ``psi_err`` (rad).
        cross_track_term_rad (float): Stanley nonlinear cross-track term (rad).
        lookahead_dist_m (float): Active speed-adaptive lookahead distance ``L_d`` (m).
    """

    wheel_pct: float
    stanley_rad: float
    pure_pursuit_rad: float
    blended_rad: float
    heading_error_rad: float
    cross_track_term_rad: float
    lookahead_dist_m: float


class HybridStanleyPurePursuitController:
    """Blended Stanley + Pure Pursuit lateral controller for high-speed cornering.

    Description:
        Uses perspective-corrected dashed-line slopes (``near_slope``,
        ``far_slope``, ``curvature_delta``), metric cross-track error, and
        ground-projected lookahead geometry to achieve sharp corner turn-in
        with full lock authority and smooth straightaway tracking.

    Args:
        profile (Optional[TunableProfile]): Active racing steering gains.
    """

    def __init__(self, profile: Optional[TunableProfile] = None) -> None:
        """Initialize Hybrid Stanley + Pure Pursuit controller with profile gains.

        Description:
            Stores the active ``TunableProfile`` governing Stanley heading/CTE
            gains, Pure Pursuit arc gain, and live tuning sliders.

        Args:
            profile (Optional[TunableProfile]): Optional initial tuning profile.

        Returns:
            None.
        """
        self._profile: TunableProfile = profile if profile is not None else TunableProfile()

    def update_profile(self, profile: TunableProfile) -> None:
        """Apply live parameter updates from GUI sliders or JSON config.

        Description:
            Updates Stanley, Pure Pursuit, and slider scaling gains on the next tick.

        Args:
            profile (TunableProfile): Validated parameter profile.

        Returns:
            None.
        """
        self._profile = profile

    def compute(
        self,
        near_slope: float,
        far_slope: float,
        curvature_delta: float,
        cross_track_error_m: float,
        speed_mps: float,
        ground_points: Optional[List[Tuple[float, float]]] = None,
        pid_trim_pct: float = 0.0,
    ) -> HybridSteeringOutput:
        """Compute hybrid Stanley + Pure Pursuit steering command in [0.0, 100.0]%.

        Description:
            Sanitizes all inputs against non-finite values, evaluates the
            Stanley heading + nonlinear cross-track term, evaluates the
            speed-adaptive Pure Pursuit arc term along ``ground_points``,
            blends both angles, adds optional light integral/derivative trim,
            and maps radians linearly onto ``[0.0, 100.0]%`` (full lock at
            ``+-SIM_CAR_MAX_STEER_RAD``).

        Args:
            near_slope (float): Near-field dashed-line heading angle ``psi_near`` (rad).
            far_slope (float): Far-field dashed-line heading angle ``psi_far`` (rad).
            curvature_delta (float): Heading change ``psi_far - psi_near`` (rad).
            cross_track_error_m (float): Lateral offset from dashed center line in meters
                (>0 lane center is right of car, <0 left).
            speed_mps (float): Current/target vehicle longitudinal speed in m/s.
            ground_points (Optional[List[Tuple[float, float]]]): Projected ground-plane
                centerline points ``(z_fwd_m, y_lat_m)``.
            pid_trim_pct (float): Optional light PID integral/derivative trim in %.

        Returns:
            HybridSteeringOutput: Clamped wheel percentage and full diagnostic terms.
        """
        psi_near = self._safe_finite(near_slope, 0.0)
        psi_far = self._safe_finite(far_slope, 0.0)
        d_psi = self._safe_finite(curvature_delta, psi_far - psi_near)
        cte_m = self._safe_finite(cross_track_error_m, 0.0)
        v_mps = max(0.0, self._safe_finite(speed_mps, 0.0))
        trim_pct = self._safe_finite(pid_trim_pct, 0.0)

        # Live Tab 2 slider responsiveness while honoring exact profile gains at defaults
        kp_ratio = self._profile.pid_kp / max(settings.EPSILON_SAFE_DIV, settings.DEFAULT_PID_KP)
        kp_scale = max(
            settings.HYBRID_GAIN_SCALE_MIN,
            min(settings.HYBRID_GAIN_SCALE_MAX, kp_ratio),
        )
        ff_ratio = self._profile.curvature_ff_gain / max(
            settings.EPSILON_SAFE_DIV,
            settings.DEFAULT_CURVATURE_FF_GAIN,
        )
        ff_scale = max(
            settings.HYBRID_GAIN_SCALE_MIN,
            min(settings.HYBRID_GAIN_SCALE_MAX, ff_ratio),
        )

        k_psi = self._profile.stanley_heading_gain * ff_scale
        k_e = self._profile.stanley_cte_gain * kp_scale
        k_pp = self._profile.pure_pursuit_gain

        # 1. Stanley Steering Law:
        #    delta_stanley = k_psi * psi_err + tightening_boost + atan(k_e * e_ct / (v + k_soft))
        psi_err = (
            settings.STANLEY_NEAR_SLOPE_WEIGHT * psi_near
            + settings.STANLEY_FAR_SLOPE_WEIGHT * psi_far
        )
        tightening_boost = (
            settings.STANLEY_CURVATURE_DELTA_GAIN * d_psi
            if (psi_far * d_psi) > 0.0
            else 0.0
        )
        cte_term = math.atan2(k_e * cte_m, v_mps + settings.STANLEY_SOFTENING_MPS)
        stanley_rad = k_psi * psi_err + tightening_boost + cte_term

        # 2. Pure Pursuit Lookahead Curvature Law:
        #    delta_pp = atan(2 * L_eff * sin(alpha) / L_d)
        lookahead_m = max(
            settings.PURE_PURSUIT_MIN_LOOKAHEAD_M,
            min(
                settings.PURE_PURSUIT_MAX_LOOKAHEAD_M,
                settings.PURE_PURSUIT_MIN_LOOKAHEAD_M
                + settings.PURE_PURSUIT_LOOKAHEAD_GAIN_SEC * v_mps,
            ),
        )
        z_la, y_la = self._select_lookahead_point(
            ground_points=ground_points,
            lookahead_m=lookahead_m,
            fallback_cte_m=cte_m,
            fallback_heading_rad=psi_err,
        )
        eff_dist = max(settings.PURE_PURSUIT_MIN_DIST_M, math.hypot(z_la, y_la))
        alpha = math.atan2(y_la, max(settings.PURE_PURSUIT_MIN_DIST_M, z_la))
        wheelbase_eff = settings.SIM_CAR_WHEELBASE_M * k_pp
        pure_pursuit_rad = math.atan((2.0 * wheelbase_eff * math.sin(alpha)) / eff_dist)

        # 3. Blend Stanley + Pure Pursuit and map radians linearly to [0.0, 100.0]%
        blended_rad = (
            settings.HYBRID_STANLEY_WEIGHT * stanley_rad
            + settings.HYBRID_PURE_PURSUIT_WEIGHT * pure_pursuit_rad
        )
        steer_norm = blended_rad / max(settings.EPSILON_SAFE_DIV, settings.SIM_CAR_MAX_STEER_RAD)
        raw_wheel = (
            settings.WHEEL_PERCENT_CENTER
            + steer_norm * settings.WHEEL_PERCENT_CENTER
            + settings.HYBRID_PID_TRIM_SCALE * trim_pct
        )
        wheel_pct = max(
            settings.WHEEL_PERCENT_MIN,
            min(settings.WHEEL_PERCENT_MAX, raw_wheel),
        )

        return HybridSteeringOutput(
            wheel_pct=wheel_pct,
            stanley_rad=stanley_rad,
            pure_pursuit_rad=pure_pursuit_rad,
            blended_rad=blended_rad,
            heading_error_rad=psi_err,
            cross_track_term_rad=cte_term,
            lookahead_dist_m=eff_dist,
        )

    @staticmethod
    def _select_lookahead_point(
        ground_points: Optional[List[Tuple[float, float]]],
        lookahead_m: float,
        fallback_cte_m: float,
        fallback_heading_rad: float,
    ) -> Tuple[float, float]:
        """Select or interpolate the ground-plane target at chord distance ``lookahead_m``.

        Description:
            Walks ``ground_points`` bottom-to-top to find the first point at or
            beyond ``lookahead_m`` and linearly interpolates along that segment.
            Falls back cleanly to a geometric ray projection when ``ground_points``
            is empty or shorter than 2 points.

        Args:
            ground_points (Optional[List[Tuple[float, float]]]): Ground trajectory ``(z_m, y_m)``.
            lookahead_m (float): Target speed-adaptive lookahead distance in meters.
            fallback_cte_m (float): Near-field lateral offset used if trajectory missing.
            fallback_heading_rad (float): Blended heading used if trajectory missing.

        Returns:
            Tuple[float, float]: Lookahead coordinates ``(z_la_m, y_la_m)``.
        """
        if not ground_points:
            return (
                lookahead_m,
                fallback_cte_m + lookahead_m * math.tan(fallback_heading_rad),
            )

        if len(ground_points) == 1:
            return ground_points[0]

        prev_z, prev_y = ground_points[0]
        prev_d = math.hypot(prev_z, prev_y)
        if prev_d >= lookahead_m:
            return (prev_z, prev_y)

        for curr_z, curr_y in ground_points[1:]:
            curr_d = math.hypot(curr_z, curr_y)
            if curr_d >= lookahead_m:
                span = max(settings.EPSILON_SAFE_DIV, curr_d - prev_d)
                frac = max(0.0, min(1.0, (lookahead_m - prev_d) / span))
                return (
                    prev_z + frac * (curr_z - prev_z),
                    prev_y + frac * (curr_y - prev_y),
                )
            prev_z, prev_y, prev_d = curr_z, curr_y, curr_d

        return ground_points[-1]

    @staticmethod
    def _safe_finite(value: float, default: float) -> float:
        """Return ``float(value)`` if finite, otherwise ``default``.

        Description:
            Guards steering math against ``NaN`` or infinite inputs.

        Args:
            value (float): Candidate scalar value.
            default (float): Safe fallback value if non-finite.

        Returns:
            float: Sanitized finite float.
        """
        fval = float(value)
        return fval if math.isfinite(fval) else default
