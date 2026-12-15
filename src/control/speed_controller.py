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
from typing import Optional, Sequence, Tuple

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
        self._speed_state: str = settings.SPEED_STATE_STRAIGHT
        self._straight_streak: int = 0
        self._last_commanded_speed: Optional[float] = None
        self._brake_pulse_frames: int = 0
        self._prev_turn_queued: bool = False
        self._is_live_rc: bool = False
        self._corner_exit_timer_sec: float = 0.0
        self._filt_curvature: float = 0.0

    @property
    def is_live_rc(self) -> bool:
        """Return True when real mini-RC speed limits are active instead of simulator speeds.

        input: none
        output: bool live RC mode flag
        """
        return self._is_live_rc

    def set_live_rc_mode(self, is_live_rc: bool) -> None:
        """Switch speed envelope between grip-safe physical RC car limits and simulator limits.

        input: is_live_rc (bool)
        output: None
        """
        self._is_live_rc = bool(is_live_rc)

    def _active_speed_envelope(self) -> Tuple[float, float, float, float]:
        """Return active (cruise_pct, max_straight_pct, min_curve_pct, safe_corner_cap_pct) for current source.

        input: none
        output: tuple of four speed percentage floats
        """
        if self._is_live_rc:
            cruise = self._profile.real_target_cruise_speed_pct
            max_straight = self._profile.real_max_straight_speed_pct
            min_curve = self._profile.real_min_curve_speed_pct
            corner_cap = self._profile.real_max_safe_corner_speed_pct
        else:
            cruise = self._profile.target_cruise_speed_pct
            max_straight = self._profile.max_straight_speed_pct
            min_curve = self._profile.min_curve_speed_pct
            corner_cap = settings.MAX_SAFE_CORNER_SPEED_PCT
        cruise_top = min(
            settings.SPEED_PERCENT_MAX,
            cruise * settings.CRUISE_STRAIGHT_BOOST_FACTOR,
        )
        eff_max = min(max_straight, cruise_top)
        eff_min = min(eff_max, min_curve)
        eff_cruise = min(eff_max, max(eff_min, cruise))
        eff_corner_cap = min(eff_max, max(eff_min, corner_cap))
        return (eff_cruise, eff_max, eff_min, eff_corner_cap)

    @property
    def last_speed_state(self) -> str:
        """Return the active preview-based driving speed state string.

        input: none
        output: state constant string (STRAIGHT, APPROACHING_TURN, TURNING, or RECOVERY)
        """
        return self._speed_state

    def reset(self) -> None:
        """Reset driving speed state hysteresis counters and slew-rate history.

        input: none
        output: None
        """
        self._last_corner_phase = settings.CORNER_PHASE_STRAIGHT
        self._speed_state = settings.SPEED_STATE_STRAIGHT
        self._straight_streak = 0
        self._last_commanded_speed = None
        self._brake_pulse_frames = 0
        self._prev_turn_queued = False
        self._corner_exit_timer_sec = 0.0
        self._filt_curvature = 0.0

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
        s_curve_ahead: bool = False,
    ) -> Tuple[float, str]:
        """Compute Slow-In, Fast-Out speed percentage AND active racing corner phase.

        input: lateral_error (float), curvature (float), lane_detected (bool), using_turn_memory (bool), slope_rate (float), near_slope (float), far_slope (float), curvature_delta (float), s_curve_ahead (bool)
        output: tuple of (speed_pct, corner_phase)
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

        # Master Speed scaled speed envelope (real mini-RC vs simulator)
        effective_cruise_spd, effective_max_spd, effective_min_spd, _ = self._active_speed_envelope()

        # Baseline weighted error + curvature demand
        base_demand = (
            settings.SPEED_ERROR_WEIGHT * err_mag
            + settings.SPEED_CURVATURE_WEIGHT * curv_mag
        ) / max(
            settings.EPSILON_SAFE_DIV,
            settings.SPEED_ERROR_WEIGHT + settings.SPEED_CURVATURE_WEIGHT,
        )
        has_slope_signals = (abs_near > 0.0) or (abs_far > 0.0) or (abs_delta > 0.0)

        # 3-Phase Slow-In / Fast-Out classification (suppress APEX_ACCEL when opposite S-curve looms ahead!)
        is_apex_accel = (
            has_slope_signals
            and lane_detected
            and not s_curve_ahead
            and abs_near >= settings.APEX_MIN_NEAR_SLOPE_RAD
            and abs_far < abs_near * settings.APEX_STRAIGHTENING_RATIO
            and err_mag <= settings.APEX_MAX_LATERAL_ERROR
        )
        slope_brake_trigger = (
            s_curve_ahead
            or abs_far >= settings.BRAKE_ENTRY_FAR_SLOPE_RAD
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

    @staticmethod
    def estimate_physical_curvature(
        curvature: float,
        bend_metric: float,
        near_slope: float,
        far_slope: float,
        ground_points: Optional[Sequence[Tuple[float, float]]] = None,
        is_live_rc: bool = False,
    ) -> float:
        """Estimate physical road curvature magnitude |kappa| in 1/m from multi-zone vision and ground geometry.

        input: curvature (float), bend_metric (float), near_slope (float), far_slope (float), ground_points (Optional[Sequence[Tuple[float, float]]]), is_live_rc (bool)
        output: non-negative physical curvature magnitude kappa in 1/m
        """
        curv_mag = 1.0 if not math.isfinite(curvature) else min(1.0, abs(float(curvature)))
        bend_mag = 1.0 if not math.isfinite(bend_metric) else max(0.0, min(1.0, float(bend_metric)))
        abs_near = 0.0 if not math.isfinite(near_slope) else abs(float(near_slope))
        abs_far = 0.0 if not math.isfinite(far_slope) else abs(float(far_slope))

        slope_blend = max(
            settings.F1_KAPPA_NEAR_SLOPE_WEIGHT * abs_near
            + settings.F1_KAPPA_FAR_SLOPE_WEIGHT * abs_far,
            abs_far,
        ) / max(settings.EPSILON_SAFE_DIV, settings.F1_KAPPA_SLOPE_NORM_RAD)
        slope_norm = min(1.0, slope_blend)
        norm_signal = max(
            settings.F1_KAPPA_CURVATURE_WEIGHT * curv_mag
            + settings.F1_KAPPA_BEND_WEIGHT * bend_mag,
            slope_norm,
        )
        kappa_scale = (
            settings.F1_REAL_CURVATURE_TO_KAPPA_SCALE
            if is_live_rc
            else settings.F1_SIM_CURVATURE_TO_KAPPA_SCALE
        )
        vision_kappa = norm_signal * kappa_scale

        # Optional 3-point Menger curvature from metric ground-plane dash coordinates (z_fwd, y_lat)
        if ground_points is not None and len(ground_points) >= settings.F1_GROUND_FIT_MIN_POINTS:
            valid_pts = [
                (float(pt[0]), float(pt[1]))
                for pt in ground_points
                if len(pt) >= 2 and math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))
            ]
            if len(valid_pts) >= settings.F1_GROUND_FIT_MIN_POINTS:
                p0 = valid_pts[0]
                p1 = valid_pts[len(valid_pts) // 2]
                p2 = valid_pts[-1]
                a = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                b = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                c = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
                if c >= settings.F1_GROUND_FIT_MIN_SPAN_M and (a * b * c) > settings.EPSILON_SAFE_DIV:
                    twice_area = abs(
                        (p1[0] - p0[0]) * (p2[1] - p0[1])
                        - (p1[1] - p0[1]) * (p2[0] - p0[0])
                    )
                    menger_kappa = (2.0 * twice_area) / (a * b * c)
                    max_k = (
                        settings.F1_GROUND_FIT_MAX_KAPPA_REAL
                        if is_live_rc
                        else settings.F1_GROUND_FIT_MAX_KAPPA_SIM
                    )
                    clamped_menger = min(max_k, menger_kappa)
                    w_g = settings.F1_GROUND_FIT_BLEND_WEIGHT
                    return max(0.0, (1.0 - w_g) * vision_kappa + w_g * clamped_menger)
        return max(0.0, vision_kappa)

    @staticmethod
    def compute_curvature_speed_limit_mps(
        kappa_inv_m: float,
        is_live_rc: bool = False,
    ) -> float:
        """Compute F1 lateral-grip speed ceiling v_max(kappa) = sqrt(a_lat_max / max(kappa_min, |kappa|)).

        input: kappa_inv_m (float) road curvature magnitude in 1/m, is_live_rc (bool)
        output: curvature-limited speed ceiling in m/s clamped to active chassis top speed
        """
        chassis = settings.REAL_CHASSIS_PROFILE if is_live_rc else settings.SIM_CHASSIS_PROFILE
        a_lat_max = settings.F1_REAL_A_LAT_MAX_MPS2 if is_live_rc else settings.F1_SIM_A_LAT_MAX_MPS2
        raw_k = abs(float(kappa_inv_m)) if math.isfinite(kappa_inv_m) else settings.F1_GROUND_FIT_MAX_KAPPA_SIM
        eff_k = max(settings.F1_MIN_KAPPA_INV_M, raw_k)
        v_limit = math.sqrt(max(0.0, a_lat_max) / eff_k)
        return max(0.0, min(chassis.max_speed_mps, v_limit))

    @staticmethod
    def compute_braking_distance_m(
        current_speed_mps: float,
        target_corner_speed_mps: float,
        latency_ms: float = 0.0,
        is_live_rc: bool = False,
    ) -> float:
        """Compute kinematic braking distance d_brake = max(0, v^2 - v_corner^2)/(2*a_brake) + v*tau_latency.

        input: current_speed_mps (float), target_corner_speed_mps (float), latency_ms (float), is_live_rc (bool)
        output: required braking + reaction lookahead distance in meters
        """
        v_now = max(0.0, float(current_speed_mps)) if math.isfinite(current_speed_mps) else 0.0
        v_tgt = max(0.0, float(target_corner_speed_mps)) if math.isfinite(target_corner_speed_mps) else 0.0
        tau_sec = max(0.0, float(latency_ms) if math.isfinite(latency_ms) else 0.0) * settings.F1_LATENCY_MS_TO_SEC
        a_brake = settings.F1_REAL_A_BRAKE_MPS2 if is_live_rc else settings.F1_SIM_A_BRAKE_MPS2
        kinematic_d = max(0.0, (v_now * v_now) - (v_tgt * v_tgt)) / max(
            settings.EPSILON_SAFE_DIV, 2.0 * a_brake
        )
        reaction_d = v_now * tau_sec
        return kinematic_d + reaction_d

    @staticmethod
    def compute_friction_circle_scale(
        steering_ratio: float,
        is_live_rc: bool = False,
    ) -> float:
        """Compute remaining longitudinal traction budget (1 - |steer|^p) clamped to safe floor.

        input: steering_ratio (float) normalized steering magnitude in [0, 1], is_live_rc (bool)
        output: friction-circle longitudinal throttle multiplier in [min_grip, 1.0]
        """
        steer_mag = max(0.0, min(1.0, abs(float(steering_ratio)) if math.isfinite(steering_ratio) else 1.0))
        exponent = settings.F1_FRICTION_EXPONENT_REAL if is_live_rc else settings.F1_FRICTION_EXPONENT_SIM
        min_grip = settings.F1_FRICTION_MIN_GRIP_REAL if is_live_rc else settings.F1_FRICTION_MIN_GRIP_SIM
        return max(min_grip, min(1.0, 1.0 - (steer_mag ** exponent)))

    def compute_preview_speed(
        self,
        near_error: float,
        far_error: float,
        bend_metric: float,
        steering_ratio: float,
        confidence: float,
        dt: float,
        curvature: float = 0.0,
        lane_detected: bool = True,
        using_turn_memory: bool = False,
        slope_rate: float = 0.0,
        near_slope: float = 0.0,
        far_slope: float = 0.0,
        curvature_delta: float = 0.0,
        missed_time_sec: float = 0.0,
        in_recovery: bool = False,
        num_dashes: int = settings.STRAIGHT_HIGH_SPEED_MIN_DASHES,
        turn_queued: bool = False,
        turn_executing: bool = False,
        s_curve_ahead: bool = False,
        nav_committed: bool = False,
        current_speed_mps: Optional[float] = None,
        latency_ms: float = 0.0,
        ground_points: Optional[Sequence[Tuple[float, float]]] = None,
        corner_type: str = settings.CORNER_TYPE_STRAIGHT,
    ) -> Tuple[float, str, str]:
        """Compute F1 curvature-limited, braking-point-scheduled, friction-circle-coupled target speed.

        input: near_error (float), far_error (float), bend_metric (float), steering_ratio (float), confidence (float), dt (float), curvature (float), lane_detected (bool), using_turn_memory (bool), slope_rate (float), near_slope (float), far_slope (float), curvature_delta (float), missed_time_sec (float), in_recovery (bool), num_dashes (int), turn_queued (bool), turn_executing (bool), s_curve_ahead (bool), nav_committed (bool), current_speed_mps (Optional[float]), latency_ms (float), ground_points (Optional[Sequence[Tuple[float, float]]]), corner_type (str)
        output: tuple of (commanded_speed_pct, corner_phase, speed_state)
        """
        safe_dt = max(
            settings.PID_MIN_DT_SEC,
            min(settings.PID_MAX_DT_SEC, float(dt) if math.isfinite(dt) else settings.SIM_DT_SEC),
        )
        e_near_mag = 1.0 if not math.isfinite(near_error) else min(1.0, abs(float(near_error)))
        e_far_mag = 1.0 if not math.isfinite(far_error) else min(1.0, abs(float(far_error)))
        bend_mag = 1.0 if not math.isfinite(bend_metric) else max(0.0, min(1.0, float(bend_metric)))
        steer_mag = max(0.0, min(1.0, abs(float(steering_ratio)) if math.isfinite(steering_ratio) else 0.0))
        conf_val = max(0.0, min(1.0, float(confidence) if math.isfinite(confidence) else 0.0))
        abs_near = abs(float(near_slope)) if math.isfinite(near_slope) else 0.0
        abs_far = abs(float(far_slope)) if math.isfinite(far_slope) else 0.0
        missed_s = max(0.0, float(missed_time_sec) if math.isfinite(missed_time_sec) else 0.0)

        effective_cruise_spd, effective_max_spd, effective_min_spd, safe_corner_cap = (
            self._active_speed_envelope()
        )

        # Speed-adaptive earlier braking margin when DRIVE SPEED > 50%
        if effective_cruise_spd > settings.HIGH_SPEED_THRESHOLD_PCT:
            hi_span = max(
                settings.EPSILON_SAFE_DIV,
                settings.MAX_TARGET_CRUISE_SPEED_PCT - settings.HIGH_SPEED_THRESHOLD_PCT,
            )
            hi_frac = min(
                1.0,
                (effective_cruise_spd - settings.HIGH_SPEED_THRESHOLD_PCT) / hi_span,
            )
            early_scale = 1.0 - hi_frac * (1.0 - settings.HIGH_SPEED_EARLY_BRAKE_MIN_SCALE)
        else:
            early_scale = 1.0

        eff_bend_approach = settings.SPEED_BEND_APPROACH_THRESHOLD * early_scale
        eff_far_approach = settings.SPEED_FAR_ERR_APPROACH_THRESHOLD * early_scale
        eff_far_slope_brake = settings.BRAKE_ENTRY_FAR_SLOPE_RAD * early_scale

        # Optional brief active brake pulse when entering a newly queued sharp turn from high speed
        turn_active_now = bool(turn_queued or turn_executing)
        if (
            turn_active_now
            and not self._prev_turn_queued
            and self._last_commanded_speed is not None
            and self._last_commanded_speed >= settings.PRE_TURN_BRAKE_PULSE_SPEED_TRIGGER_PCT
        ):
            self._brake_pulse_frames = settings.PRE_TURN_BRAKE_PULSE_FRAMES
        self._prev_turn_queued = turn_active_now

        # Smooth curvature continuously to prevent frame-to-frame corner speed bouncing
        raw_curv_val = float(curvature) if math.isfinite(curvature) else 0.0
        c_alpha = settings.SPEED_CURVATURE_EMA_ALPHA
        self._filt_curvature = (1.0 - c_alpha) * self._filt_curvature + c_alpha * raw_curv_val

        # 1. Evaluate base Slow-In/Fast-Out speed & phase using smoothed curvature
        base_speed, phase = self.compute_with_phase(
            lateral_error=near_error,
            curvature=self._filt_curvature,
            lane_detected=lane_detected,
            using_turn_memory=using_turn_memory,
            slope_rate=slope_rate,
            near_slope=near_slope,
            far_slope=far_slope,
            curvature_delta=curvature_delta,
            s_curve_ahead=s_curve_ahead,
        )

        # 2. Driving State Hysteresis: fast to slow down, cautious to accelerate back to STRAIGHT
        is_blind_beyond_brief = (
            (not lane_detected)
            and (not using_turn_memory)
            and (missed_s > settings.BRIEF_LOSS_CRAWL_MAX_SEC)
        )
        is_turning = (
            turn_executing
            or nav_committed
            or s_curve_ahead
            or abs_near >= settings.SPEED_TURNING_SLOPE_THRESHOLD
            or steer_mag >= settings.SPEED_TURNING_STEER_RATIO_THRESHOLD
        )
        is_approaching = (
            turn_queued
            or s_curve_ahead
            or bend_mag >= eff_bend_approach
            or e_far_mag >= eff_far_approach
            or abs_far >= eff_far_slope_brake
        )
        max_straight_bend = (
            settings.REAL_SPEED_STRAIGHT_MAX_BEND
            if self._is_live_rc
            else settings.SPEED_STRAIGHT_MAX_BEND
        )
        max_straight_near = (
            settings.REAL_SPEED_STRAIGHT_MAX_NEAR_ERR
            if self._is_live_rc
            else settings.SPEED_STRAIGHT_MAX_NEAR_ERR
        )
        max_straight_far = (
            settings.REAL_SPEED_STRAIGHT_MAX_FAR_ERR
            if self._is_live_rc
            else settings.SPEED_STRAIGHT_MAX_FAR_ERR
        )
        straight_hyst_frames = (
            settings.REAL_SPEED_STRAIGHT_HYSTERESIS_FRAMES
            if self._is_live_rc
            else settings.SPEED_STRAIGHT_HYSTERESIS_FRAMES
        )
        max_straight_steer_ratio = min(
            settings.SPEED_STRAIGHT_MAX_STEER_RATIO,
            settings.STRAIGHT_ACCEL_MAX_STEER_DEV_PCT
            / max(settings.EPSILON_SAFE_DIV, settings.WHEEL_PERCENT_CENTER),
        )
        is_calm_straight = (
            lane_detected
            and not in_recovery
            and not turn_active_now
            and not nav_committed
            and not s_curve_ahead
            and num_dashes >= settings.STRAIGHT_HIGH_SPEED_MIN_DASHES
            and abs_near < settings.STRAIGHT_MAX_SLOPE_RAD
            and abs_far <= settings.TURN_EXIT_MAX_FAR_SLOPE_RAD
            and bend_mag <= max_straight_bend
            and e_near_mag <= max_straight_near
            and e_far_mag <= max_straight_far
            and steer_mag <= max_straight_steer_ratio
            and conf_val >= settings.SPEED_STRAIGHT_MIN_CONFIDENCE
        )

        if in_recovery or is_blind_beyond_brief:
            self._speed_state = settings.SPEED_STATE_RECOVERY
            self._straight_streak = 0
        elif is_turning:
            self._speed_state = settings.SPEED_STATE_TURNING
            self._straight_streak = 0
        elif is_approaching:
            self._speed_state = settings.SPEED_STATE_APPROACHING_TURN
            self._straight_streak = 0
        elif is_calm_straight:
            self._straight_streak += 1
            if (
                self._speed_state == settings.SPEED_STATE_STRAIGHT
                or self._straight_streak >= straight_hyst_frames
            ):
                self._speed_state = settings.SPEED_STATE_STRAIGHT
        else:
            self._straight_streak = 0
            if self._speed_state == settings.SPEED_STATE_RECOVERY and lane_detected:
                self._speed_state = settings.SPEED_STATE_APPROACHING_TURN

        # 3. F1 Continuous Curvature-Limited Speed Law + Kinematic Braking Window + Friction Circle
        chassis = settings.REAL_CHASSIS_PROFILE if self._is_live_rc else settings.SIM_CHASSIS_PROFILE
        kappa_inv_m = self.estimate_physical_curvature(
            curvature=self._filt_curvature,
            bend_metric=bend_mag,
            near_slope=abs_near,
            far_slope=abs_far,
            ground_points=ground_points,
            is_live_rc=self._is_live_rc,
        )
        v_curv_mps = self.compute_curvature_speed_limit_mps(kappa_inv_m, is_live_rc=self._is_live_rc)
        v_curv_ratio = v_curv_mps / max(settings.EPSILON_SAFE_DIV, chassis.max_speed_mps)
        v_curv_pct = max(
            effective_min_spd,
            min(effective_max_spd, effective_max_spd * v_curv_ratio),
        )
        friction_scale = self.compute_friction_circle_scale(steer_mag, is_live_rc=self._is_live_rc)
        v_friction_pct = effective_min_spd + (effective_max_spd - effective_min_spd) * friction_scale

        # Kinematic braking-point check: hold straightaway speed until d_corner <= d_brake + margin
        v_curr_mps = (
            max(0.0, float(current_speed_mps))
            if (current_speed_mps is not None and math.isfinite(current_speed_mps))
            else chassis.speed_pct_to_mps(
                self._last_commanded_speed
                if self._last_commanded_speed is not None
                else effective_cruise_spd
            )
        )
        d_brake_m = self.compute_braking_distance_m(
            current_speed_mps=v_curr_mps,
            target_corner_speed_mps=v_curv_mps,
            latency_ms=latency_ms,
            is_live_rc=self._is_live_rc,
        )
        preview_dist_m = (
            settings.F1_REAL_FAR_PREVIEW_DIST_M
            if self._is_live_rc
            else settings.F1_SIM_FAR_PREVIEW_DIST_M
        )
        lat_extra_margin_m = (
            (max(0.0, float(latency_ms)) / settings.PERCENT_SCALE)
            * settings.REAL_LATENCY_BRAKE_MARGIN_PER_100MS_M
            if (self._is_live_rc and math.isfinite(latency_ms))
            else 0.0
        )
        brake_margin_m = (
            settings.F1_REAL_BRAKE_MARGIN_M + lat_extra_margin_m
            if self._is_live_rc
            else settings.F1_SIM_BRAKE_MARGIN_M
        )
        abs_delta = abs(float(curvature_delta)) if math.isfinite(curvature_delta) else 0.0
        urgency = max(
            bend_mag,
            e_far_mag,
            min(1.0, abs_far / max(settings.EPSILON_SAFE_DIV, settings.F1_KAPPA_SLOPE_NORM_RAD)),
            min(1.0, abs_delta / max(settings.EPSILON_SAFE_DIV, settings.BRAKE_ENTRY_MAX_DELTA_RAD)),
        )
        est_corner_dist_m = preview_dist_m * max(
            settings.F1_BRAKE_URGENCY_DIST_MIN_RATIO,
            1.0 - (1.0 - settings.F1_BRAKE_URGENCY_DIST_MIN_RATIO) * urgency,
        )
        in_braking_window = (
            (d_brake_m + brake_margin_m) >= est_corner_dist_m
            or abs_delta >= settings.BRAKE_ENTRY_CURV_DELTA_RAD
        )

        # Preview demand from bend anticipation, near error, and steering demand magnitude
        preview_demand = min(
            1.0,
            settings.SPEED_BEND_WEIGHT * bend_mag
            + settings.SPEED_NEAR_ERR_WEIGHT * e_near_mag
            + settings.SPEED_STEER_DEMAND_WEIGHT * steer_mag,
        )
        preview_target = effective_max_spd - preview_demand * (
            effective_max_spd - effective_min_spd
        )

        # Sharp corner hard cap applies strictly to Live RC, queued/executing turns, S-curves, or extreme hairpins
        is_hard_sharp_cap = (
            self._is_live_rc
            or turn_queued
            or turn_executing
            or s_curve_ahead
            or (
                bend_mag >= settings.F1_SHARP_CAP_BEND
                and steer_mag >= settings.F1_SHARP_CAP_STEER_RATIO
            )
        )

        if self._speed_state == settings.SPEED_STATE_STRAIGHT:
            target_speed = max(base_speed, preview_target)
            if not self._is_live_rc:
                target_speed = min(effective_max_spd, max(target_speed, min(v_curv_pct, v_friction_pct)))
            if num_dashes < settings.STRAIGHT_HIGH_SPEED_MIN_DASHES:
                target_speed = min(target_speed, effective_cruise_spd)
        elif self._speed_state == settings.SPEED_STATE_APPROACHING_TURN:
            if is_hard_sharp_cap:
                approach_cap = effective_min_spd + settings.SPEED_APPROACH_CAP_FRACTION * (
                    effective_max_spd - effective_min_spd
                )
                target_speed = min(base_speed, preview_target, approach_cap, safe_corner_cap)
            elif in_braking_window:
                target_speed = min(base_speed, v_curv_pct, v_friction_pct)
            else:
                # Outside kinematic braking window on approach -> stay fast up to curvature ceiling
                target_speed = min(effective_max_spd, v_curv_pct, v_friction_pct)
            if phase == settings.CORNER_PHASE_STRAIGHT:
                phase = settings.CORNER_PHASE_BRAKE_ENTRY
        elif self._speed_state == settings.SPEED_STATE_TURNING:
            if is_hard_sharp_cap:
                target_speed = min(base_speed, preview_target, safe_corner_cap)
            else:
                target_speed = min(v_curv_pct, v_friction_pct)
        else:
            target_speed = settings.LOST_LANE_SPEED_PCT

        brake_pulse_active = False
        if self._brake_pulse_frames > 0 and turn_active_now:
            self._brake_pulse_frames -= 1
            brake_pulse_active = True
            target_speed = min(target_speed, settings.PRE_TURN_BRAKE_PULSE_SPEED_PCT)
            phase = settings.CORNER_PHASE_BRAKE_ENTRY
        elif not turn_active_now:
            self._brake_pulse_frames = 0

        # 4. Confidence speed governor + brief gap crawl floor (prevents stutter on dash gaps)
        if not lane_detected and not using_turn_memory:
            if missed_s <= settings.BRIEF_LOSS_CRAWL_MAX_SEC and conf_val >= settings.ANTI_STALL_MIN_CONFIDENCE:
                target_speed = max(
                    target_speed,
                    effective_min_spd * settings.BRIEF_LOSS_CRAWL_RATIO,
                )
            else:
                target_speed = settings.LOST_LANE_SPEED_PCT
        elif conf_val < settings.CONFIDENCE_FULL_SPEED_THRESHOLD:
            conf_ratio = conf_val / max(settings.EPSILON_SAFE_DIV, settings.CONFIDENCE_FULL_SPEED_THRESHOLD)
            conf_scale = settings.CONFIDENCE_SPEED_FLOOR_RATIO + (
                1.0 - settings.CONFIDENCE_SPEED_FLOOR_RATIO
            ) * conf_ratio
            target_speed *= conf_scale

        # 5. High-steering-lock anti-stall floor ONLY on trusted detected frames (NEVER during blind HOLD!)
        if (
            lane_detected
            and not using_turn_memory
            and not brake_pulse_active
            and target_speed > settings.SPEED_PERCENT_MIN
            and conf_val >= settings.ANTI_STALL_MIN_CONFIDENCE
            and steer_mag >= settings.ANTI_STALL_STEER_THRESHOLD_RATIO
        ):
            lock_span = max(
                settings.EPSILON_SAFE_DIV,
                1.0 - settings.ANTI_STALL_STEER_THRESHOLD_RATIO,
            )
            lock_frac = min(1.0, (steer_mag - settings.ANTI_STALL_STEER_THRESHOLD_RATIO) / lock_span)
            anti_stall_floor = effective_min_spd * settings.ANTI_STALL_FLOOR_RATIO * lock_frac
            target_speed = max(target_speed, anti_stall_floor)

        target_speed = max(
            settings.SPEED_PERCENT_MIN,
            min(settings.SPEED_PERCENT_MAX, float(target_speed)),
        )

        if self._speed_state in (
            settings.SPEED_STATE_TURNING,
            settings.SPEED_STATE_APPROACHING_TURN,
        ) or turn_active_now:
            self._corner_exit_timer_sec = settings.CORNER_EXIT_RAMP_DURATION_SEC
        elif self._corner_exit_timer_sec > 0.0:
            self._corner_exit_timer_sec = max(0.0, self._corner_exit_timer_sec - safe_dt)

        # 6. Asymmetric speed rate limiting (instant cut on Turn Queue/brake pulse, gentle corner-exit ramp)
        if (
            self._last_commanded_speed is None
            or target_speed <= settings.SPEED_PERCENT_MIN
            or brake_pulse_active
            or (turn_active_now and target_speed < self._last_commanded_speed)
        ):
            slewed_speed = target_speed
        elif target_speed < self._last_commanded_speed:
            max_drop = settings.SPEED_MAX_DECEL_PCT_PER_SEC * safe_dt
            slewed_speed = max(target_speed, self._last_commanded_speed - max_drop)
        else:
            if self._corner_exit_timer_sec > 0.0:
                accel_rate = (
                    settings.CORNER_EXIT_ACCEL_PCT_PER_SEC
                    if self._is_live_rc
                    else settings.F1_SIM_CORNER_EXIT_ACCEL_PCT_PER_SEC
                )
            else:
                accel_rate = (
                    settings.REAL_SPEED_MAX_ACCEL_PCT_PER_SEC
                    if self._is_live_rc
                    else settings.F1_SIM_ACCEL_PCT_PER_SEC
                )
            max_rise = accel_rate * safe_dt
            slewed_speed = min(target_speed, self._last_commanded_speed + max_rise)

        self._last_commanded_speed = max(
            settings.SPEED_PERCENT_MIN,
            min(settings.SPEED_PERCENT_MAX, float(slewed_speed)),
        )
        self._last_corner_phase = phase
        return (self._last_commanded_speed, phase, self._speed_state)
