"""Near-Slope Dominant Hybrid Stanley + Pure Pursuit autonomous steering controller.

Description:
    Combines near-dash slope dominance (``k_near * near_slope + k_far * far_slope
    + k_lat * lateral_error``) with an anti-drift straight-line deadband and
    speed-adaptive Pure Pursuit geometric arc tracking. Ensures dead-straight
    stability (zero frame-1 left drift), calm straightaways when distant turns
    appear high in the ROI, and full steering lock authority in tight 90-degree
    corners and U-turn hairpins.
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from src.config import TunableProfile, settings
from src.config.settings import ChassisKinematicsProfile


@dataclass(frozen=True)
class HybridSteeringOutput:
    """Detailed steering breakdown emitted by ``HybridStanleyPurePursuitController``.

    Description:
        Provides the final clamped ``wheel_pct`` [0.0, 100.0]% together with
        exact Stanley, Pure Pursuit, heading-error, cross-track, and lookahead
        diagnostics for telemetry and unit testing.

    Args:
        wheel_pct (float): Commanded steering percentage in [0.0, 100.0]%.
        stanley_rad (float): Near-dominant Stanley steering contribution in radians.
        pure_pursuit_rad (float): Pure Pursuit arc steering contribution in radians.
        blended_rad (float): Fused steering angle before saturation (radians).
        heading_error_rad (float): Deadbanded near/far heading error ``psi_err`` (rad).
        cross_track_term_rad (float): Nonlinear cross-track term (rad).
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
    """Near-slope dominant Hybrid Stanley + Pure Pursuit racing controller.

    Description:
        Steers primarily from the closest chained center dashes right ahead of
        the car (``near_slope`` + ``lateral_error``) with an anti-drift
        deadband (ignoring tiny <3 deg slopes and <0.03 lateral offsets),
        subtle far-slope preview, and speed-adaptive Pure Pursuit geometric
        lookahead so tight corners reach full [0, 100]% steering lock cleanly.

    Args:
        profile (Optional[TunableProfile]): Active racing steering gains.
    """

    def __init__(
        self,
        profile: Optional[TunableProfile] = None,
        chassis_profile: Optional[ChassisKinematicsProfile] = None,
    ) -> None:
        """Initialize Hybrid steering controller with configured profile gains and physical chassis model.

        input: profile (Optional[TunableProfile]), chassis_profile (Optional[ChassisKinematicsProfile])
        output: None
        """
        self._profile: TunableProfile = profile if profile is not None else TunableProfile()
        self._chassis: ChassisKinematicsProfile = (
            chassis_profile if chassis_profile is not None else settings.SIM_CHASSIS_PROFILE
        )
        self._prev_e_near: Optional[float] = None
        self._filt_d_e_near: float = 0.0

    @property
    def chassis_profile(self) -> ChassisKinematicsProfile:
        """Return active physical chassis kinematics profile.

        input: none
        output: ChassisKinematicsProfile dataclass
        """
        return self._chassis

    def set_chassis_profile(self, chassis_profile: ChassisKinematicsProfile) -> None:
        """Switch active physical chassis kinematics profile between simulator and real mini RC car.

        input: chassis_profile (ChassisKinematicsProfile)
        output: None
        """
        self._chassis = chassis_profile

    def reset_derivative(self) -> None:
        """Clear image-space derivative memory cleanly on every mode or state transition.

        input: none
        output: None
        """
        self._prev_e_near = None
        self._filt_d_e_near = 0.0

    def update_profile(self, profile: TunableProfile) -> None:
        """Apply live parameter updates from GUI sliders or JSON config.

        Description:
            Updates steering gains immediately on the next frame tick.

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
        lateral_error: Optional[float] = None,
        far_lateral_error: float = 0.0,
        latency_ms: float = 0.0,
        dt: float = settings.SIM_DT_SEC,
        near_lateral_error: Optional[float] = None,
        active_turn_dir: int = 0,
        inner_wall_margin: Optional[float] = None,
    ) -> HybridSteeringOutput:
        """Compute corridor-aware image-space PD+FF steering with counter-turn eN attenuation and derivative damping.

        input: near_slope (float), far_slope (float), curvature_delta (float), cross_track_error_m (float), speed_mps (float), ground_points (Optional[List[Tuple[float, float]]]), pid_trim_pct (float), lateral_error (Optional[float]), far_lateral_error (float), latency_ms (float), dt (float), near_lateral_error (Optional[float]), active_turn_dir (int), inner_wall_margin (Optional[float])
        output: HybridSteeringOutput containing clamped wheel_pct and diagnostic terms
        """
        _ = latency_ms  # Kinematic latency compensation already applied upstream; never double-attenuate gains
        psi_near = self._safe_finite(near_slope, 0.0)
        psi_far = self._safe_finite(far_slope, 0.0)
        d_psi = self._safe_finite(curvature_delta, psi_far - psi_near)
        cte_m = self._safe_finite(cross_track_error_m, 0.0)
        v_mps = max(0.0, self._safe_finite(speed_mps, 0.0))
        trim_pct = self._safe_finite(pid_trim_pct, 0.0)
        safe_dt = max(
            settings.PID_MIN_DT_SEC,
            min(settings.PID_MAX_DT_SEC, self._safe_finite(dt, settings.SIM_DT_SEC)),
        )

        half_lane_m = max(settings.EPSILON_SAFE_DIV, self._chassis.lane_width_m * 0.5)
        raw_lat_err = (
            self._safe_finite(lateral_error, 0.0)
            if lateral_error is not None
            else max(-1.0, min(1.0, cte_m / half_lane_m))
        )
        raw_near_err = (
            self._safe_finite(near_lateral_error, raw_lat_err)
            if near_lateral_error is not None
            else raw_lat_err
        )

        # Anti-drift soft deadband: eliminate frame-1 drift on straight centered dashes
        near_eff = self._apply_soft_deadband(psi_near, settings.STRAIGHT_SLOPE_DEADBAND_RAD)
        far_eff = self._apply_soft_deadband(psi_far, settings.STRAIGHT_SLOPE_DEADBAND_RAD)
        lat_eff = self._apply_soft_deadband(raw_lat_err, settings.STRAIGHT_LATERAL_DEADBAND)
        near_err_eff = self._apply_soft_deadband(raw_near_err, settings.STRAIGHT_LATERAL_DEADBAND)
        raw_far_lat = self._safe_finite(far_lateral_error, 0.0)
        far_lat_eff = self._apply_soft_deadband(raw_far_lat, settings.STRAIGHT_LATERAL_DEADBAND)
        cte_eff_m = 0.0 if lat_eff == 0.0 else cte_m

        # dt-aware low-pass filtered derivative of normalized near lateral error (suppresses dash-pop kicks)
        if self._prev_e_near is None:
            raw_d_e = 0.0
        else:
            raw_d_e = max(
                -settings.CORE_PD_DERIVATIVE_CLAMP,
                min(settings.CORE_PD_DERIVATIVE_CLAMP, (near_err_eff - self._prev_e_near) / safe_dt),
            )
        self._prev_e_near = near_err_eff
        dt_alpha = 1.0 - math.exp(
            -safe_dt / max(settings.EPSILON_SAFE_DIV, settings.PID_DERIVATIVE_TAU_SEC)
        )
        d_alpha = min(settings.DERIV_EMA_ALPHA, dt_alpha)
        self._filt_d_e_near = (1.0 - d_alpha) * self._filt_d_e_near + d_alpha * raw_d_e

        # Corridor-based cornering: resolve active corner direction from position-invariant bend + far slope
        if active_turn_dir != 0:
            active_sign = 1 if active_turn_dir > 0 else -1
            bend_delta = (raw_far_lat - near_err_eff) * float(active_sign)
            far_curving_active = (
                (raw_far_lat * float(active_sign)) >= settings.CORNER_ACTIVE_FAR_ERR_THRESHOLD
                or (
                    bend_delta >= settings.CORNER_ACTIVE_BEND_DELTA
                    and (psi_far * float(active_sign)) >= settings.CORNER_ACTIVE_SLOPE_THRESHOLD_RAD
                )
            )
            corner_dir = active_sign if far_curving_active else 0
        elif abs(raw_far_lat) >= settings.CORNER_ACTIVE_FAR_ERR_THRESHOLD:
            corner_dir = 1 if raw_far_lat > 0.0 else -1
        else:
            corner_dir = 0

        # Smooth inside-corridor attenuation: full suppression up to CORNER_INSIDE_RAMP_START_EN (0.38),
        # ramping smoothly to 1.0 by CORNER_INSIDE_SAFE_EN_MAX (0.62) to avoid step whiplash or inner-border cuts.
        wall_clearance_safe = (
            inner_wall_margin is None
            or float(inner_wall_margin) > settings.CORNER_INNER_WALL_SAFETY_MARGIN
        )
        inside_en_mag = max(0.0, -(near_err_eff * float(corner_dir))) if corner_dir != 0 else 0.0
        inside_corridor_safe = corner_dir == 0 or inside_en_mag < settings.CORNER_INSIDE_SAFE_EN_MAX
        inner_wall_safe = wall_clearance_safe and inside_corridor_safe

        # Inside an active turn with safe inner-border margin, heavily attenuate opposite-sign eN
        # so slight inside-of-dash offset NEVER fights Kf*eF or straightens/counter-steers mid-turn!
        lat_eff_used = lat_eff
        near_err_used = near_err_eff
        cte_eff_m_used = cte_eff_m
        deriv_used = self._filt_d_e_near
        if corner_dir != 0 and inner_wall_safe:
            base_en_scale = (
                settings.CORNER_INSIDE_EN_SCALE
                if self._chassis.wheelbase_m < settings.SIM_CAR_WHEELBASE_M * 0.5
                else settings.SIM_CORNER_INSIDE_EN_SCALE
            )
            if inside_en_mag <= settings.CORNER_INSIDE_RAMP_START_EN:
                en_scale = base_en_scale
            else:
                ramp_span = max(
                    settings.EPSILON_SAFE_DIV,
                    settings.CORNER_INSIDE_SAFE_EN_MAX - settings.CORNER_INSIDE_RAMP_START_EN,
                )
                ramp_t = min(1.0, (inside_en_mag - settings.CORNER_INSIDE_RAMP_START_EN) / ramp_span)
                en_scale = base_en_scale + (1.0 - base_en_scale) * ramp_t
            if (lat_eff_used * float(corner_dir)) < 0.0:
                lat_eff_used *= en_scale
                cte_eff_m_used *= en_scale
            if (near_err_used * float(corner_dir)) < 0.0:
                near_err_used *= en_scale
            # Clamp counter-turn derivative kicks caused by bottom dashes scrolling out of FOV
            if (deriv_used * float(corner_dir)) < 0.0:
                max_counter_d = settings.CORNER_DERIV_MAX_COUNTER_NORM / max(
                    settings.EPSILON_SAFE_DIV, settings.CORE_PD_KD
                )
                deriv_used = max(-max_counter_d, min(max_counter_d, deriv_used))

        # Speed-adaptive lookahead scaling normalized against active chassis top speed
        speed_frac = max(
            0.0,
            min(1.0, v_mps / max(settings.EPSILON_SAFE_DIV, self._chassis.max_speed_mps)),
        )
        kf_speed_scale = settings.CORE_PD_SPEED_KF_MIN_SCALE + speed_frac * (
            settings.CORE_PD_SPEED_KF_MAX_SCALE - settings.CORE_PD_SPEED_KF_MIN_SCALE
        )

        # Live Tab 2 slider responsiveness while honoring exact profile gains at defaults
        kp_ratio = self._profile.pid_kp / max(settings.EPSILON_SAFE_DIV, settings.DEFAULT_PID_KP)
        kp_scale = max(
            settings.HYBRID_GAIN_SCALE_MIN,
            min(settings.HYBRID_GAIN_SCALE_MAX, kp_ratio),
        )
        kd_ratio = self._profile.pid_kd / max(settings.EPSILON_SAFE_DIV, settings.DEFAULT_PID_KD)
        kd_scale = max(
            settings.HYBRID_GAIN_SCALE_MIN,
            min(settings.HYBRID_GAIN_SCALE_MAX, kd_ratio),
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

        # 1. Stanley & Pure Pursuit geometric terms (scaled to active chassis profile)
        psi_err = (
            settings.STANLEY_NEAR_SLOPE_WEIGHT * near_eff
            + settings.STANLEY_FAR_SLOPE_WEIGHT * far_eff
        )
        cte_term = math.atan2(k_e * cte_eff_m_used, v_mps + settings.STANLEY_SOFTENING_MPS)
        stanley_rad = k_psi * psi_err + cte_term

        chassis_scale = self._chassis.wheelbase_m / max(
            settings.EPSILON_SAFE_DIV, settings.SIM_CAR_WHEELBASE_M
        )
        min_la = settings.PURE_PURSUIT_MIN_LOOKAHEAD_M * chassis_scale
        max_la = settings.PURE_PURSUIT_MAX_LOOKAHEAD_M * chassis_scale
        min_dist = settings.PURE_PURSUIT_MIN_DIST_M * chassis_scale
        lookahead_m = max(
            min_la,
            min(max_la, min_la + settings.PURE_PURSUIT_LOOKAHEAD_GAIN_SEC * v_mps),
        )
        if near_eff == 0.0 and lat_eff == 0.0 and far_eff == 0.0:
            eff_dist = lookahead_m
            pure_pursuit_rad = 0.0
        else:
            z_la, y_la = self._select_lookahead_point(
                ground_points=ground_points,
                lookahead_m=lookahead_m,
                fallback_cte_m=cte_eff_m_used,
                fallback_heading_rad=psi_err,
            )
            eff_dist = max(min_dist, math.hypot(z_la, y_la))
            alpha = math.atan2(y_la, max(min_dist, z_la))
            wheelbase_eff = self._chassis.wheelbase_m * k_pp
            pure_pursuit_rad = math.atan((2.0 * wheelbase_eff * math.sin(alpha)) / eff_dist)

        # 2. Unified Image-Space Normalized PD + Feedforward Core with High-Speed & Real-Latency Gain Scheduling:
        #    u = G_steer * (Kp(v) * e_primary + Kd(v) * d(e_near)/dt + Kf(v) * e_far + K_slp(v) * psi_err)
        is_sim_chassis = self._chassis.wheelbase_m >= settings.SIM_CAR_WHEELBASE_M * 0.5
        safe_lat_ms = max(0.0, self._safe_finite(latency_ms, 0.0))
        real_straight_damped = (
            not is_sim_chassis
            and safe_lat_ms >= settings.REAL_LATENCY_DAMP_MIN_MS
            and abs(near_eff) < settings.REAL_LATENCY_STRAIGHT_MAX_SLOPE_RAD
            and abs(raw_far_lat - near_err_eff) < settings.REAL_LATENCY_STRAIGHT_MAX_BEND_DELTA
        )
        if is_sim_chassis and v_mps > settings.F1_SIM_STEER_SCHED_REF_MPS:
            v_excess = v_mps - settings.F1_SIM_STEER_SCHED_REF_MPS
            kp_v_scale = max(
                settings.F1_SIM_STEER_SCHED_MIN_GAIN,
                1.0 / (1.0 + settings.F1_SIM_STEER_KP_SCHED_SLOPE * v_excess),
            )
            kd_v_scale = 1.0 + settings.F1_SIM_STEER_KD_SCHED_SLOPE * v_excess
            kf_v_scale = 1.0
        elif real_straight_damped:
            # Critically damp straight-line lane centering on narrow 11cm tracks under ~170-200ms latency,
            # scaling Kp down smoothly at high straightaway speeds (60%-100%) to prevent 4cm-wheelbase zig-zag!
            speed_damp = (
                max(
                    settings.LIVE_STRAIGHT_HIGH_SPEED_MIN_KP_SCALE,
                    settings.LIVE_STRAIGHT_HIGH_SPEED_REF_MPS / max(settings.EPSILON_SAFE_DIV, v_mps),
                )
                if v_mps > settings.LIVE_STRAIGHT_HIGH_SPEED_REF_MPS
                else 1.0
            )
            kp_v_scale = settings.REAL_LATENCY_STRAIGHT_KP_SCALE * speed_damp
            kd_v_scale = settings.REAL_LATENCY_STRAIGHT_KD_SCALE
            kf_v_scale = settings.REAL_LATENCY_STRAIGHT_KF_SCALE
        elif (
            not is_sim_chassis
            and safe_lat_ms >= settings.REAL_LATENCY_DAMP_MIN_MS
            and v_mps > settings.LIVE_LATENCY_LEAD_MIN_SPEED_MPS
        ):
            # Speed x Latency predictive early turn-in lead on real mini-RC corners
            v_span = max(
                settings.EPSILON_SAFE_DIV,
                settings.LIVE_LATENCY_LEAD_MAX_SPEED_MPS - settings.LIVE_LATENCY_LEAD_MIN_SPEED_MPS,
            )
            v_frac = min(1.0, (v_mps - settings.LIVE_LATENCY_LEAD_MIN_SPEED_MPS) / v_span)
            lat_frac = min(
                1.2,
                safe_lat_ms / max(settings.EPSILON_SAFE_DIV, settings.LIVE_LATENCY_LEAD_REF_MS),
            )
            lead_norm = min(1.0, v_frac * lat_frac)
            kp_v_scale = 1.0
            kd_v_scale = 1.0
            kf_v_scale = 1.0 + lead_norm * settings.LIVE_LATENCY_FAR_LEAD_GAIN
        else:
            kp_v_scale = 1.0
            kd_v_scale = 1.0
            kf_v_scale = 1.0

        e_primary = (
            settings.CORE_PD_LAT_ERR_WEIGHT * lat_eff_used
            + settings.CORE_PD_NEAR_ERR_WEIGHT * near_err_used
        )
        # Anti-inside-cut guard on simulator: when already inside centerline during a long sweeper,
        # progressively taper inward far-lookahead pull so the car never cuts across the inner border.
        far_inside_scale = 1.0
        if is_sim_chassis and corner_dir != 0:
            inside_lat = max(0.0, -(lat_eff * float(corner_dir)))
            if inside_lat > settings.F1_SIM_INSIDE_FAR_ATTEN_START_LAT:
                span = max(
                    settings.EPSILON_SAFE_DIV,
                    settings.F1_SIM_INSIDE_FAR_ATTEN_END_LAT
                    - settings.F1_SIM_INSIDE_FAR_ATTEN_START_LAT,
                )
                frac = min(1.0, (inside_lat - settings.F1_SIM_INSIDE_FAR_ATTEN_START_LAT) / span)
                far_inside_scale = 1.0 - frac * (1.0 - settings.F1_SIM_INSIDE_FAR_ATTEN_MIN_SCALE)

        # On simulator sustained high-speed corners (|near_slope| >= APEX_HUG_MIN_SLOPE_RAD), keep Kp
        # centering crisp while matching far feedforward to physical Ackermann curvature (preserving full
        # speed-adaptive far-preview anticipation on straight approaches!).
        in_sim_fast_curve = (
            is_sim_chassis
            and v_mps > settings.F1_SIM_STEER_SCHED_REF_MPS
            and abs(near_eff) >= settings.APEX_HUG_MIN_SLOPE_RAD
        )
        sim_far_scale = settings.F1_SIM_FF_FAR_SCALE if in_sim_fast_curve else 1.0
        sim_slope_scale = settings.F1_SIM_FF_SLOPE_SCALE if in_sim_fast_curve else 1.0
        real_kp_damp = 1.0 if is_sim_chassis else kp_v_scale
        u_pd_ff = settings.CORE_PD_STEER_GAIN * (
            (settings.CORE_PD_KP * kp_scale * real_kp_damp) * e_primary
            + (settings.CORE_PD_KD * kd_scale * kd_v_scale) * deriv_used
            + (settings.CORE_PD_KF * ff_scale * kf_speed_scale * kf_v_scale * sim_far_scale * far_inside_scale) * far_lat_eff
            + (settings.CORE_PD_SLOPE_GAIN * ff_scale * sim_slope_scale) * psi_err
        )

        # Blend light geometric Pure Pursuit assist ONLY when curving
        curve_demand = min(
            1.0,
            max(abs(near_eff), abs(far_eff), abs(d_psi))
            / max(settings.EPSILON_SAFE_DIV, settings.ADAPTIVE_PP_CURVATURE_SCALE),
        )
        adaptive_pp = settings.ADAPTIVE_PP_MIN_BLEND + curve_demand * (
            settings.ADAPTIVE_PP_MAX_BLEND - settings.ADAPTIVE_PP_MIN_BLEND
        )
        pp_weight = (
            adaptive_pp
            if (near_eff != 0.0 or lat_eff != 0.0)
            else adaptive_pp * settings.STANLEY_FAR_SLOPE_WEIGHT
        )
        max_steer = max(settings.EPSILON_SAFE_DIV, self._chassis.max_steer_rad)
        pp_norm = max(-1.0, min(1.0, pure_pursuit_rad / max_steer))
        steer_norm = (1.0 - pp_weight) * u_pd_ff + pp_weight * pp_norm

        if near_eff != 0.0 and (near_eff * d_psi) > 0.0:
            steer_norm += (settings.STANLEY_CURVATURE_DELTA_GAIN * d_psi) / max_steer

        # 3. Corner Inner-Edge Protection: anti-swing-out hold & inner-wall-gated apex cap
        if abs(far_lat_eff) >= settings.INNER_EDGE_PRE_TURN_FAR_THRESHOLD:
            turn_sign = 1.0 if far_lat_eff > 0.0 else -1.0
            hugging_inside = (
                not inner_wall_safe
                and min(lat_eff * turn_sign, near_err_eff * turn_sign)
                <= -settings.INNER_EDGE_APEX_ERROR_THRESHOLD
            )
            if hugging_inside:
                # Inner-apex protection ONLY when inner solid border is actually close
                if (steer_norm * turn_sign) > settings.INNER_EDGE_APEX_OUTER_CAP_NORM:
                    steer_norm = turn_sign * settings.INNER_EDGE_APEX_OUTER_CAP_NORM
            elif (steer_norm * turn_sign) < -settings.INNER_EDGE_SWING_HOLD_MAX_OPPOSITE_NORM:
                # Anti-swing-out: suppress opposite counter-swing when turning
                steer_norm = -turn_sign * settings.INNER_EDGE_SWING_HOLD_MAX_OPPOSITE_NORM

        blended_rad = steer_norm * max_steer

        # Piecewise / exponential cornering curve: calm on straights, aggressive full lock on sharp 90-deg turns
        if abs(psi_near) >= settings.FULL_LOCK_SHARP_SLOPE_RAD:
            steer_norm = math.copysign(1.0, psi_near)
        elif abs(steer_norm) > settings.NONLINEAR_CORNER_KNEE:
            knee = settings.NONLINEAR_CORNER_KNEE
            excess = min(1.0, (abs(steer_norm) - knee) / max(settings.EPSILON_SAFE_DIV, 1.0 - knee))
            boosted = knee + (1.0 - knee) * (excess ** settings.NONLINEAR_CORNER_BOOST_EXP)
            steer_norm = math.copysign(boosted, steer_norm)

        # Keep pure zero inside deadband; suppress counter-turn PID derivative trim kicks mid-corner
        applied_trim = (
            0.0
            if (near_eff == 0.0 and far_eff == 0.0 and lat_eff == 0.0 and far_lat_eff == 0.0)
            else settings.HYBRID_PID_TRIM_SCALE * trim_pct
        )
        if corner_dir != 0 and inner_wall_safe and (applied_trim * float(corner_dir)) < 0.0:
            applied_trim = 0.0
        raw_offset = steer_norm * settings.WHEEL_PERCENT_CENTER + applied_trim
        # Smooth micro-correction ramp near center prevents straight-line actuator chatter
        ramp = settings.STEERING_DEADZONE_RAMP_PCT
        if 0.0 < abs(raw_offset) < ramp:
            raw_offset = raw_offset * (abs(raw_offset) / ramp)
        raw_wheel = settings.WHEEL_PERCENT_CENTER + raw_offset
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
    def _apply_soft_deadband(value: float, deadband: float) -> float:
        """Apply continuous soft deadband zeroing tiny jitter inside ``[-deadband, +deadband]``.

        Description:
            Eliminates straight-line micro-wander while keeping control output
            smooth and continuous right outside the deadband boundary.

        Args:
            value (float): Raw signed error or angle.
            deadband (float): Non-negative deadband half-width.

        Returns:
            float: Deadbanded signed value.
        """
        mag = abs(value)
        if mag <= deadband:
            return 0.0
        return math.copysign(mag - deadband, value)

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
