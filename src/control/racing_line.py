"""F1-inspired 4-phase racing line planner with strict border safety and glitch immunity.

input: track geometry, far/near preview slopes, solid border clearances, lane width, and latency context
output: RacingLinePlan dataclass driving bounded Outside-In, Late Apex, Exit, and S-Curve Sacrifice offsets
"""

from dataclasses import dataclass
import math
from typing import Optional

from src.config import settings


@dataclass(frozen=True)
class RacingLinePlan:
    """Immutable per-frame output of the 4-phase F1 racing line planner.

    input: phase, corner_type, lateral_offset, turn_direction, early_efar_scale, speed_cap_factor, suppress_exit_accel, s_curve_sacrifice_active, outer_wall_clamped, inner_wall_clamped
    output: typed RacingLinePlan telemetry and control modifier bundle
    """

    phase: str = settings.RACING_LINE_PHASE_STRAIGHT
    corner_type: str = settings.CORNER_TYPE_STRAIGHT
    lateral_offset: float = 0.0
    turn_direction: int = 0
    early_efar_scale: float = 1.0
    speed_cap_factor: float = 1.0
    suppress_exit_accel: bool = False
    s_curve_sacrifice_active: bool = False
    outer_wall_clamped: bool = False
    inner_wall_clamped: bool = False


class RacingLinePlanner:
    """Computes bounded, phase-aware racing-line lateral offsets and corner speed modifiers.

    input: per-frame vision slopes, errors, solid border clearances, lane width, and live-RC flags
    output: smooth, border-clamped RacingLinePlan across STRAIGHT, APPROACH_OUTSIDE, LATE_APEX_TURN, and EXIT_OR_CHAIN
    """

    def __init__(self) -> None:
        """Initialize racing-line phase state and temporal confirmation counters.

        input: none
        output: None
        """
        self._phase: str = settings.RACING_LINE_PHASE_STRAIGHT
        self._current_offset: float = 0.0
        self._active_turn_dir: int = 0
        self._turn_frames: int = 0
        self._opposite_streak: int = 0
        self._straight_streak: int = 0
        self._last_plan: RacingLinePlan = RacingLinePlan()

    @property
    def phase(self) -> str:
        """Return the active racing-line phase identifier.

        input: none
        output: active phase string (STRAIGHT, APPROACH_OUTSIDE, LATE_APEX_TURN, or EXIT_OR_CHAIN)
        """
        return self._phase

    @property
    def current_offset(self) -> float:
        """Return the current smoothed signed lateral offset in normalized lane units.

        input: none
        output: signed lateral offset float (<0 shifts target LEFT, >0 shifts target RIGHT)
        """
        return self._current_offset

    @property
    def last_plan(self) -> RacingLinePlan:
        """Return the most recently computed RacingLinePlan.

        input: none
        output: last RacingLinePlan dataclass
        """
        return self._last_plan

    def reset(self) -> None:
        """Clear all temporal racing-line state back to neutral STRAIGHT.

        input: none
        output: None
        """
        self._phase = settings.RACING_LINE_PHASE_STRAIGHT
        self._current_offset = 0.0
        self._active_turn_dir = 0
        self._turn_frames = 0
        self._opposite_streak = 0
        self._straight_streak = 0
        self._last_plan = RacingLinePlan()

    def update(
        self,
        near_slope: float,
        far_slope: float,
        curvature: float,
        near_error: float,
        far_error: float,
        boundary_visible: bool,
        left_border_x_norm: Optional[float],
        right_border_x_norm: Optional[float],
        lane_width_m: Optional[float],
        queued_dir: int = 0,
        committed_turn_dir: int = 0,
        last_wheel_pct: float = settings.WHEEL_PERCENT_CENTER,
        is_live_rc: bool = False,
        latency_ms: float = 0.0,
        frame_age_ms: float = 0.0,
        dt: float = settings.SIM_DT_SEC,
        speed_mps: float = 0.0,
    ) -> RacingLinePlan:
        """Advance the 4-phase racing line state machine by one frame with strict safety clamping.

        input: near_slope (float), far_slope (float), curvature (float), near_error (float), far_error (float), boundary_visible (bool), left_border_x_norm (Optional[float]), right_border_x_norm (Optional[float]), lane_width_m (Optional[float]), queued_dir (int), committed_turn_dir (int), last_wheel_pct (float), is_live_rc (bool), latency_ms (float), frame_age_ms (float), dt (float), speed_mps (float)
        output: bounded, finite RacingLinePlan
        """
        # 1. Input sanitization: never raise or emit NaN/Inf on corrupted or stale telemetry
        _ = self._safe_positive(dt, settings.SIM_DT_SEC)
        invalid_core = (
            not self._is_finite(near_slope)
            or not self._is_finite(far_slope)
            or not self._is_finite(curvature)
            or not self._is_finite(near_error)
            or not self._is_finite(far_error)
        )
        safe_age_ms = self._safe_finite(frame_age_ms, 0.0)
        is_stale_frame = safe_age_ms > settings.MAX_FRESH_FRAME_AGE_MS
        if invalid_core or is_stale_frame:
            self._decay_offset_safely(settings.RACING_LINE_ABORT_DECAY_ALPHA)
            self._phase = settings.RACING_LINE_PHASE_STRAIGHT
            self._active_turn_dir = 0
            self._turn_frames = 0
            self._opposite_streak = 0
            self._straight_streak = 0
            plan = RacingLinePlan(
                phase=self._phase,
                lateral_offset=self._current_offset,
                turn_direction=0,
                early_efar_scale=1.0,
                speed_cap_factor=(
                    settings.RACING_LINE_PROACTIVE_SLOW_IN_FACTOR
                    if is_stale_frame
                    else 1.0
                ),
                suppress_exit_accel=True,
                s_curve_sacrifice_active=False,
            )
            self._last_plan = plan
            return plan

        ns = float(near_slope)
        fs = float(far_slope)
        curv = float(curvature)
        en = max(-1.0, min(1.0, float(near_error)))
        ef = max(-1.0, min(1.0, float(far_error)))
        wheel_dev = abs(self._safe_finite(last_wheel_pct, settings.WHEEL_PERCENT_CENTER) - settings.WHEEL_PERCENT_CENTER)
        q_dir = 1 if queued_dir > 0 else (-1 if queued_dir < 0 else 0)
        c_dir = 1 if committed_turn_dir > 0 else (-1 if committed_turn_dir < 0 else 0)

        left_b = self._safe_optional_finite(left_border_x_norm)
        right_b = self._safe_optional_finite(right_border_x_norm)
        lane_scale = self._compute_lane_width_scale(lane_width_m, is_live_rc)
        margin_boost = (
            settings.RACING_LINE_LIVE_LATENCY_MARGIN_BOOST
            if (is_live_rc or self._safe_finite(latency_ms, 0.0) >= settings.PERCENT_SCALE)
            else 0.0
        )

        # 2. Detect upcoming / active corner signals with 1-frame outlier immunity
        turn_signal = (
            settings.APEX_HUG_NEAR_SLOPE_WEIGHT * ns
            + settings.APEX_HUG_FAR_SLOPE_WEIGHT * fs
        )
        raw_far_dir = self._resolve_far_direction(q_dir, fs, ef, turn_signal)
        raw_near_dir = 1 if ns > settings.STRAIGHT_SLOPE_DEADBAND_RAD else (
            -1 if ns < -settings.STRAIGHT_SLOPE_DEADBAND_RAD else 0
        )

        is_straight_frame = (
            abs(ns) <= settings.STRAIGHT_MAX_SLOPE_RAD
            and abs(fs) <= settings.TURN_EXIT_MAX_FAR_SLOPE_RAD
            and abs(curv) <= settings.TURN_EXIT_MAX_CURVATURE
            and abs(ef) <= settings.TURN_EXIT_MAX_FAR_ERR
            and q_dir == 0
        )
        upcoming_sharp = (
            abs(curv) >= settings.RACING_LINE_APPROACH_CURVATURE_MIN
            or abs(fs) >= settings.RACING_LINE_APPROACH_FAR_SLOPE_MIN_RAD
            or abs(ef) >= settings.RACING_LINE_APPROACH_FAR_ERR_MIN
            or q_dir != 0
        )
        safe_lat_ms = max(0.0, self._safe_finite(latency_ms, 0.0))
        safe_v_mps = max(0.0, self._safe_finite(speed_mps, 0.0))
        lead_norm = 0.0
        if is_live_rc and safe_v_mps > settings.LIVE_LATENCY_LEAD_MIN_SPEED_MPS and safe_lat_ms > 0.0:
            v_span = max(
                settings.EPSILON_SAFE_DIV,
                settings.LIVE_LATENCY_LEAD_MAX_SPEED_MPS - settings.LIVE_LATENCY_LEAD_MIN_SPEED_MPS,
            )
            v_frac = min(1.0, (safe_v_mps - settings.LIVE_LATENCY_LEAD_MIN_SPEED_MPS) / v_span)
            lat_frac = min(1.2, safe_lat_ms / max(settings.EPSILON_SAFE_DIV, settings.LIVE_LATENCY_LEAD_REF_MS))
            lead_norm = min(1.0, v_frac * lat_frac)
        eff_turn_in_far_err = (
            settings.LIVE_WIDE_IN_TURN_IN_FAR_ERR
            - lead_norm * settings.LIVE_LATENCY_EARLY_TURN_IN_EF_SHIFT
        )
        early_live_turn_in = (
            is_live_rc
            and raw_far_dir != 0
            and abs(ef) >= eff_turn_in_far_err
            and (
                abs(ef - en) >= (settings.LIVE_FULL_LOCK_MIN_BEND_DELTA - lead_norm * settings.LIVE_LATENCY_EARLY_LOCK_BEND_SHIFT)
                or abs(fs) >= settings.RACING_LINE_APPROACH_FAR_SLOPE_MIN_RAD
            )
        )
        entering_turn_now = (
            abs(ns) >= settings.RACING_LINE_TURN_IN_NEAR_SLOPE_RAD
            or (abs(curv) >= settings.RACING_LINE_TURN_IN_CURVATURE and abs(ns) >= settings.APEX_HUG_MIN_SLOPE_RAD)
            or (c_dir != 0 and abs(ns) >= settings.APEX_HUG_MIN_SLOPE_RAD)
            or early_live_turn_in
        )
        is_sub_radius_hairpin = (
            abs(curv) >= settings.RACING_LINE_SUB_RADIUS_HAIRPIN_CURV
            or abs(turn_signal) >= settings.HAIRPIN_WIDE_ENTRY_SLOPE_RAD
            or abs(fs) >= settings.HAIRPIN_WIDE_ENTRY_FAR_SLOPE_RAD
        )

        # Update consecutive confirmation streaks (blocks 1-frame vision glitches!)
        opp_signal_now = False
        if self._active_turn_dir != 0:
            opp_dir = -self._active_turn_dir
            opp_signal_now = (
                (fs * float(opp_dir)) >= settings.S_CURVE_OPPOSITE_FAR_SLOPE_RAD
                or (ef * float(opp_dir)) >= settings.S_CURVE_OPPOSITE_FAR_ERR
            )
            if opp_signal_now:
                self._opposite_streak += 1
            else:
                self._opposite_streak = 0
        else:
            self._opposite_streak = 0

        if is_straight_frame:
            self._straight_streak += 1
        else:
            self._straight_streak = 0

        s_curve_confirmed = (
            self._active_turn_dir != 0
            and self._opposite_streak >= settings.RACING_LINE_SCURVE_CONFIRM_FRAMES
        )
        corner_type = self._classify_corner_type(
            near_slope=ns,
            far_slope=fs,
            curvature=curv,
            far_error=ef,
            queued_dir=q_dir,
            s_curve_confirmed=s_curve_confirmed,
            is_sub_radius_hairpin=is_sub_radius_hairpin,
        )

        # 3. Phase transitions (4-Phase F1 State Machine)
        if self._phase == settings.RACING_LINE_PHASE_STRAIGHT:
            if entering_turn_now and (raw_near_dir != 0 or c_dir != 0 or raw_far_dir != 0):
                self._phase = settings.RACING_LINE_PHASE_LATE_APEX_TURN
                self._active_turn_dir = raw_near_dir if raw_near_dir != 0 else (c_dir if c_dir != 0 else raw_far_dir)
                self._turn_frames = 1
            elif upcoming_sharp and raw_far_dir != 0 and abs(ns) <= settings.RACING_LINE_APPROACH_MAX_NEAR_SLOPE_RAD:
                self._phase = settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
                self._active_turn_dir = raw_far_dir
                self._turn_frames = 0
            else:
                self._active_turn_dir = 0
                self._turn_frames = 0

        elif self._phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE:
            if is_straight_frame:
                # Fake-turn / mild-kink abort -> smoothly decay back to STRAIGHT center
                self._phase = settings.RACING_LINE_PHASE_STRAIGHT
                self._active_turn_dir = 0
                self._turn_frames = 0
            elif entering_turn_now:
                self._phase = settings.RACING_LINE_PHASE_LATE_APEX_TURN
                if raw_near_dir != 0:
                    self._active_turn_dir = raw_near_dir
                elif c_dir != 0:
                    self._active_turn_dir = c_dir
                self._turn_frames = 1
            elif s_curve_confirmed and raw_far_dir != 0:
                self._active_turn_dir = raw_far_dir
                self._opposite_streak = 0

        elif self._phase == settings.RACING_LINE_PHASE_LATE_APEX_TURN:
            self._turn_frames += 1
            if s_curve_confirmed:
                self._phase = settings.RACING_LINE_PHASE_EXIT_OR_CHAIN
            elif self._straight_streak >= settings.RACING_LINE_EXIT_STRAIGHT_CONFIRM_FRAMES:
                self._phase = settings.RACING_LINE_PHASE_EXIT_OR_CHAIN
            elif c_dir != 0 and c_dir != self._active_turn_dir and not opp_signal_now:
                self._active_turn_dir = c_dir
                self._turn_frames = 1

        elif self._phase == settings.RACING_LINE_PHASE_EXIT_OR_CHAIN:
            if s_curve_confirmed:
                # Confirmed opposite Turn 2 approaching -> hold S-curve sacrifice until Turn 2 turn-in
                next_dir = -self._active_turn_dir
                if abs(ns) >= settings.RACING_LINE_TURN_IN_NEAR_SLOPE_RAD and (ns * float(next_dir)) > 0.0:
                    self._phase = settings.RACING_LINE_PHASE_LATE_APEX_TURN
                    self._active_turn_dir = next_dir
                    self._turn_frames = 1
                    self._opposite_streak = 0
            elif (
                is_straight_frame
                and wheel_dev <= settings.RACING_LINE_EXIT_ACCEL_MAX_STEER_DEV_PCT
                and abs(self._current_offset) < settings.APEX_HUG_ZERO_SNAP_EPS * settings.PERCENT_SCALE
            ):
                self._phase = settings.RACING_LINE_PHASE_STRAIGHT
                self._active_turn_dir = 0
                self._turn_frames = 0
            elif entering_turn_now and raw_near_dir != 0:
                # Back-to-back corner resumed -> re-enter LATE_APEX_TURN seamlessly
                self._phase = settings.RACING_LINE_PHASE_LATE_APEX_TURN
                self._active_turn_dir = raw_near_dir
                self._turn_frames = 1
                self._straight_streak = 0

        # 4. Compute phase target offset, wall safety bounds, and speed/efar modifiers
        target_offset = 0.0
        early_efar_scale = 1.0
        speed_cap_factor = 1.0
        suppress_exit_accel = False
        s_curve_sacrifice_active = False
        outer_clamped = False
        inner_clamped = False
        already_deep_inside = (
            self._active_turn_dir != 0
            and (en * float(self._active_turn_dir)) <= -settings.RACING_LINE_INSIDE_TARGET_MAX_EN
        )
        already_inside = (
            self._active_turn_dir != 0
            and (en * float(self._active_turn_dir)) < -settings.STRAIGHT_LATERAL_DEADBAND
        )
        already_outside = (
            self._active_turn_dir != 0
            and (en * float(self._active_turn_dir)) >= settings.LIVE_WIDE_IN_ALREADY_OUTSIDE_ERR
        )

        if self._phase == settings.RACING_LINE_PHASE_STRAIGHT:
            if (
                corner_type == settings.CORNER_TYPE_SWEEPER
                and raw_far_dir != 0
                and lane_scale > 0.0
            ):
                # U-Line fast sweeper: smooth geometric inside arc minimizing steering scrub
                u_ratio = (
                    settings.RACING_LINE_SWEEPER_U_OFFSET_RATIO
                    if is_live_rc
                    else settings.RACING_LINE_SIM_SWEEPER_U_OFFSET_RATIO
                )
                raw_u = float(raw_far_dir) * u_ratio * lane_scale
                target_offset, inner_clamped = self._apply_inner_wall_gate(
                    desired_offset=raw_u,
                    boundary_visible=boundary_visible,
                    left_b=left_b,
                    right_b=right_b,
                    margin_boost=margin_boost,
                )
            else:
                target_offset = 0.0

        elif self._phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE:
            # Phase 2: Wide-In setup + Proactive Slow-In + suppress early inward eF dive
            wide_ratio = (
                settings.RACING_LINE_WIDE_ENTRY_OFFSET_RATIO
                if is_live_rc
                else settings.RACING_LINE_SIM_WIDE_ENTRY_OFFSET_RATIO
            )
            speed_cap_factor = (
                settings.RACING_LINE_PROACTIVE_SLOW_IN_FACTOR
                if is_live_rc
                else (
                    settings.RACING_LINE_PROACTIVE_SLOW_IN_SIM_FACTOR
                    if corner_type in (settings.CORNER_TYPE_HAIRPIN, settings.CORNER_TYPE_SCURVE)
                    else 1.0
                )
            )
            suppress_exit_accel = corner_type in (
                settings.CORNER_TYPE_HAIRPIN,
                settings.CORNER_TYPE_SCURVE,
            ) or is_live_rc
            if is_live_rc and not already_outside:
                early_efar_scale = settings.RACING_LINE_EARLY_EFAR_ATTENUATION
            # F1 Wide-In: move toward the OUTSIDE (opposite side of upcoming turn) unless ALREADY
            # hugging the outside edge; outer wall gate strictly enforces safe clearance from the border!
            if self._active_turn_dir != 0 and not already_outside and lane_scale > 0.0:
                raw_wide = -float(self._active_turn_dir) * wide_ratio * lane_scale
                target_offset, outer_clamped = self._apply_outer_wall_gate(
                    desired_offset=raw_wide,
                    boundary_visible=boundary_visible,
                    left_b=left_b,
                    right_b=right_b,
                    margin_boost=margin_boost,
                )
            else:
                target_offset = 0.0

        elif self._phase == settings.RACING_LINE_PHASE_LATE_APEX_TURN:
            # Phase 3: F1 Cornering — outer-wall-gated wide line on extreme sub-radius hairpins
            # (curv >= 0.85 where inner radius < physical turn radius), and decisive INSIDE-APEX clip
            # on all standard & medium-sharp corners (strictly bounded by inner solid wall!).
            suppress_exit_accel = (
                corner_type in (settings.CORNER_TYPE_HAIRPIN, settings.CORNER_TYPE_SCURVE)
                or is_live_rc
            )
            if (
                is_sub_radius_hairpin
                and not already_inside
                and self._active_turn_dir != 0
                and lane_scale > 0.0
            ):
                wide_ratio = (
                    settings.HAIRPIN_WIDE_LINE_OFFSET_RATIO
                    if is_live_rc
                    else settings.SIM_HAIRPIN_WIDE_LINE_OFFSET_RATIO
                )
                raw_wide = -float(self._active_turn_dir) * wide_ratio * lane_scale
                target_offset, outer_clamped = self._apply_outer_wall_gate(
                    desired_offset=raw_wide,
                    boundary_visible=boundary_visible,
                    left_b=left_b,
                    right_b=right_b,
                    margin_boost=margin_boost,
                )
            elif (
                corner_type == settings.CORNER_TYPE_SWEEPER
                and self._active_turn_dir != 0
                and not (already_deep_inside if is_live_rc else already_inside)
                and lane_scale > 0.0
            ):
                # U-Line fast sweeper: smooth continuous inside geometric arc with inner-wall guard
                u_ratio = (
                    settings.RACING_LINE_LATE_APEX_OFFSET_RATIO
                    if is_live_rc
                    else settings.RACING_LINE_SIM_SWEEPER_U_OFFSET_RATIO
                )
                raw_u = float(self._active_turn_dir) * u_ratio * lane_scale
                target_offset, inner_clamped = self._apply_inner_wall_gate(
                    desired_offset=raw_u,
                    boundary_visible=boundary_visible,
                    left_b=left_b,
                    right_b=right_b,
                    margin_boost=margin_boost,
                )
            elif (
                self._active_turn_dir != 0
                and self._turn_frames >= settings.RACING_LINE_LATE_APEX_START_FRAMES
                and not (already_deep_inside if is_live_rc else already_inside)
                and lane_scale > 0.0
            ):
                apex_ratio = (
                    settings.RACING_LINE_LATE_APEX_OFFSET_RATIO
                    if is_live_rc
                    else settings.RACING_LINE_SIM_LATE_APEX_OFFSET_RATIO
                )
                ramp_idx = self._turn_frames - settings.RACING_LINE_LATE_APEX_START_FRAMES + 1
                late_progress = min(
                    1.0,
                    float(ramp_idx) / float(max(1, settings.RACING_LINE_LATE_APEX_RAMP_FRAMES)),
                )
                raw_apex = float(self._active_turn_dir) * apex_ratio * late_progress * lane_scale
                target_offset, inner_clamped = self._apply_inner_wall_gate(
                    desired_offset=raw_apex,
                    boundary_visible=boundary_visible,
                    left_b=left_b,
                    right_b=right_b,
                    margin_boost=margin_boost,
                )
            else:
                target_offset = 0.0

        elif self._phase == settings.RACING_LINE_PHASE_EXIT_OR_CHAIN:
            if s_curve_confirmed and self._active_turn_dir != 0:
                # Phase 4B — S-Curve Sacrifice: stay slightly on Turn-1 inside (= Turn-2 OUTSIDE!)
                # and suppress exit acceleration so Turn 2 enters smoothly with full grip!
                s_curve_sacrifice_active = True
                suppress_exit_accel = True
                speed_cap_factor = (
                    settings.RACING_LINE_PROACTIVE_SLOW_IN_FACTOR
                    if is_live_rc
                    else settings.RACING_LINE_PROACTIVE_SLOW_IN_SIM_FACTOR
                )
                if lane_scale > 0.0:
                    sc_ratio = (
                        settings.RACING_LINE_SCURVE_SACRIFICE_RATIO
                        if is_live_rc
                        else settings.RACING_LINE_SIM_SCURVE_SACRIFICE_RATIO
                    )
                    # Turn-1 inside == Turn-2 outside; clamp against that side's solid border!
                    raw_sac = float(self._active_turn_dir) * sc_ratio * lane_scale
                    target_offset, outer_clamped = self._apply_outer_wall_gate(
                        desired_offset=raw_sac,
                        boundary_visible=boundary_visible,
                        left_b=left_b,
                        right_b=right_b,
                        margin_boost=margin_boost,
                    )
            else:
                # Phase 4A — Normal straight exit: smoothly unwind to 0.0; Fast-Out ONLY once wheel unwinds!
                target_offset = 0.0
                suppress_exit_accel = wheel_dev > settings.RACING_LINE_EXIT_ACCEL_MAX_STEER_DEV_PCT

        # 5. Smooth rate-limited offset update (brisk wide-in on Live RC, zero jerk on fake-turn aborts)
        target_offset = max(
            -settings.RACING_LINE_MAX_ABS_OFFSET,
            min(settings.RACING_LINE_MAX_ABS_OFFSET, target_offset),
        )
        is_live_wide_engaging = (
            is_live_rc
            and self._phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
            and abs(target_offset) > abs(self._current_offset)
        )
        engage_alpha = (
            settings.RACING_LINE_LIVE_ENGAGE_ALPHA
            if is_live_wide_engaging
            else settings.RACING_LINE_ENGAGE_ALPHA
        )
        max_step = (
            settings.RACING_LINE_LIVE_MAX_OFFSET_STEP_PER_FRAME
            if is_live_wide_engaging
            else settings.RACING_LINE_MAX_OFFSET_STEP_PER_FRAME
        )
        alpha = (
            engage_alpha
            if abs(target_offset) > abs(self._current_offset)
            else (
                settings.RACING_LINE_ABORT_DECAY_ALPHA
                if target_offset == 0.0
                else settings.RACING_LINE_RELEASE_ALPHA
            )
        )
        blended = (1.0 - alpha) * self._current_offset + alpha * target_offset
        step = blended - self._current_offset
        clamped_step = max(-max_step, min(max_step, step))
        self._current_offset = max(
            -settings.RACING_LINE_MAX_ABS_OFFSET,
            min(settings.RACING_LINE_MAX_ABS_OFFSET, self._current_offset + clamped_step),
        )
        if abs(self._current_offset) < settings.APEX_HUG_ZERO_SNAP_EPS and target_offset == 0.0:
            self._current_offset = 0.0

        plan = RacingLinePlan(
            phase=self._phase,
            corner_type=corner_type,
            lateral_offset=self._current_offset,
            turn_direction=self._active_turn_dir,
            early_efar_scale=early_efar_scale,
            speed_cap_factor=speed_cap_factor,
            suppress_exit_accel=suppress_exit_accel,
            s_curve_sacrifice_active=s_curve_sacrifice_active,
            outer_wall_clamped=outer_clamped,
            inner_wall_clamped=inner_clamped,
        )
        self._last_plan = plan
        return plan

    @staticmethod
    def _classify_corner_type(
        near_slope: float,
        far_slope: float,
        curvature: float,
        far_error: float,
        queued_dir: int,
        s_curve_confirmed: bool,
        is_sub_radius_hairpin: bool,
    ) -> str:
        """Classify active track geometry into STRAIGHT, SWEEPER (U-line), HAIRPIN (V-line), or S_CURVE.

        input: near_slope (float), far_slope (float), curvature (float), far_error (float), queued_dir (int), s_curve_confirmed (bool), is_sub_radius_hairpin (bool)
        output: corner type string constant
        """
        if s_curve_confirmed:
            return settings.CORNER_TYPE_SCURVE
        if (
            is_sub_radius_hairpin
            or queued_dir != 0
            or abs(curvature) >= settings.HAIRPIN_CLASS_CURVATURE
            or abs(far_slope) >= settings.HAIRPIN_CLASS_FAR_SLOPE_RAD
            or abs(far_error) >= settings.HAIRPIN_CLASS_FAR_ERR
        ):
            return settings.CORNER_TYPE_HAIRPIN
        if (
            abs(curvature) >= settings.SWEEPER_MIN_CURVATURE
            or abs(near_slope) >= settings.SWEEPER_MIN_SLOPE_RAD
            or abs(far_slope) >= settings.SWEEPER_MIN_SLOPE_RAD
            or abs(far_error) >= settings.SWEEPER_MIN_FAR_ERR
        ):
            return settings.CORNER_TYPE_SWEEPER
        return settings.CORNER_TYPE_STRAIGHT

    def _decay_offset_safely(self, alpha: float) -> None:
        """Decay current lateral offset smoothly toward zero without exceeding max step rate.

        input: alpha (float) decay blending factor in (0, 1]
        output: None
        """
        blended = (1.0 - alpha) * self._current_offset
        step = blended - self._current_offset
        clamped_step = max(
            -settings.RACING_LINE_MAX_OFFSET_STEP_PER_FRAME,
            min(settings.RACING_LINE_MAX_OFFSET_STEP_PER_FRAME, step),
        )
        self._current_offset += clamped_step
        if abs(self._current_offset) < settings.APEX_HUG_ZERO_SNAP_EPS:
            self._current_offset = 0.0

    @staticmethod
    def _apply_outer_wall_gate(
        desired_offset: float,
        boundary_visible: bool,
        left_b: Optional[float],
        right_b: Optional[float],
        margin_boost: float,
    ) -> tuple[float, bool]:
        """Hard-gate wide-in/outside offset on verified visible outer border clearance (blind-wall fail-safe).

        input: desired_offset (float), boundary_visible (bool), left_b (Optional[float]), right_b (Optional[float]), margin_boost (float)
        output: tuple of (safe_offset, was_clamped)
        """
        if abs(desired_offset) <= settings.EPSILON_SAFE_DIV:
            return (0.0, False)
        # Blind-wall fail-safe: NEVER shift toward an unseen/occluded outer edge!
        if not boundary_visible:
            return (0.0, True)
        outer_clearance: Optional[float] = None
        if desired_offset < 0.0 and left_b is not None:
            outer_clearance = max(0.0, float(-left_b))
        elif desired_offset > 0.0 and right_b is not None:
            outer_clearance = max(0.0, float(right_b))
        if outer_clearance is None:
            return (0.0, True)

        hard_m = settings.RACING_LINE_OUTER_WALL_HARD_MARGIN + margin_boost
        safe_m = settings.RACING_LINE_OUTER_WALL_SAFETY_MARGIN + margin_boost
        if outer_clearance <= hard_m:
            return (0.0, True)
        if outer_clearance >= safe_m:
            return (desired_offset, False)
        span = max(settings.EPSILON_SAFE_DIV, safe_m - hard_m)
        scale = max(0.0, min(1.0, (outer_clearance - hard_m) / span))
        return (desired_offset * scale, True)

    @staticmethod
    def _apply_inner_wall_gate(
        desired_offset: float,
        boundary_visible: bool,
        left_b: Optional[float],
        right_b: Optional[float],
        margin_boost: float,
    ) -> tuple[float, bool]:
        """Clamp late-apex inside shift strictly away from the inner solid road border.

        input: desired_offset (float), boundary_visible (bool), left_b (Optional[float]), right_b (Optional[float]), margin_boost (float)
        output: tuple of (safe_offset, was_clamped)
        """
        if abs(desired_offset) <= settings.EPSILON_SAFE_DIV:
            return (0.0, False)
        if not boundary_visible:
            return (0.0, True)
        inner_clearance: Optional[float] = None
        if desired_offset > 0.0 and right_b is not None:
            inner_clearance = max(0.0, float(right_b))
        elif desired_offset < 0.0 and left_b is not None:
            inner_clearance = max(0.0, float(-left_b))
        if inner_clearance is None:
            return (0.0, True)

        hard_m = settings.RACING_LINE_INNER_WALL_HARD_MARGIN + margin_boost
        safe_m = settings.RACING_LINE_INNER_WALL_SAFETY_MARGIN + margin_boost
        if inner_clearance <= hard_m:
            return (0.0, True)
        if inner_clearance >= safe_m:
            return (desired_offset, False)
        span = max(settings.EPSILON_SAFE_DIV, safe_m - hard_m)
        scale = max(0.0, min(1.0, (inner_clearance - hard_m) / span))
        return (desired_offset * scale, True)

    @staticmethod
    def _compute_lane_width_scale(lane_width_m: Optional[float], is_live_rc: bool) -> float:
        """Scale racing-line offsets smoothly down to zero on narrow hand-drawn lanes or invalid widths.

        input: lane_width_m (Optional[float]), is_live_rc (bool)
        output: scaling factor in [0.0, 1.0]
        """
        if lane_width_m is None or not math.isfinite(float(lane_width_m)):
            return 0.0
        width = float(lane_width_m)
        if width <= 0.0:
            return 0.0
        min_w = (
            settings.RACING_LINE_MIN_LANE_WIDTH_REAL_M
            if is_live_rc
            else settings.RACING_LINE_MIN_LANE_WIDTH_SIM_M
        )
        nom_w = (
            settings.RACING_LINE_NOMINAL_LANE_WIDTH_REAL_M
            if is_live_rc
            else settings.RACING_LINE_NOMINAL_LANE_WIDTH_SIM_M
        )
        if width <= min_w:
            return 0.0
        if width >= nom_w:
            return 1.0
        span = max(settings.EPSILON_SAFE_DIV, nom_w - min_w)
        return max(0.0, min(1.0, (width - min_w) / span))

    @staticmethod
    def _resolve_far_direction(
        queued_dir: int,
        far_slope: float,
        far_error: float,
        turn_signal: float,
    ) -> int:
        """Resolve signed upcoming corner direction (+1 RIGHT, -1 LEFT, 0 NONE) from preview cues.

        input: queued_dir (int), far_slope (float), far_error (float), turn_signal (float)
        output: signed direction integer in {-1, 0, +1}
        """
        if queued_dir != 0:
            return 1 if queued_dir > 0 else -1
        if abs(far_slope) >= settings.RACING_LINE_APPROACH_FAR_SLOPE_MIN_RAD:
            return 1 if far_slope > 0.0 else -1
        if abs(far_error) >= settings.RACING_LINE_APPROACH_FAR_ERR_MIN:
            return 1 if far_error > 0.0 else -1
        if abs(turn_signal) >= settings.APEX_HUG_MIN_SLOPE_RAD:
            return 1 if turn_signal > 0.0 else -1
        return 0

    @staticmethod
    def _is_finite(val: float) -> bool:
        """Return True if val is a finite numeric value.

        input: val (float)
        output: bool
        """
        try:
            return math.isfinite(float(val))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _safe_finite(val: float, default: float) -> float:
        """Return finite float value or default fallback.

        input: val (float), default (float)
        output: finite float
        """
        try:
            fval = float(val)
            return fval if math.isfinite(fval) else default
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_positive(val: float, default: float) -> float:
        """Return strictly positive finite float or default fallback.

        input: val (float), default (float)
        output: positive finite float
        """
        try:
            fval = float(val)
            return fval if (math.isfinite(fval) and fval > 0.0) else default
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_optional_finite(val: Optional[float]) -> Optional[float]:
        """Return finite float if present and finite, else None.

        input: val (Optional[float])
        output: Optional[float]
        """
        if val is None:
            return None
        try:
            fval = float(val)
            return fval if math.isfinite(fval) else None
        except (TypeError, ValueError):
            return None
