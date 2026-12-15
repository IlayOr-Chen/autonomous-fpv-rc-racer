"""Dedicated test suite for F1 4-phase racing line cornering, safety bounds, and edge cases.

input: synthetic corner geometries, corrupted inputs, and closed-loop multi-mode simulations
output: automated verification of Outside-In, Late Apex, S-Curve Sacrifice, border safety, and exception resilience
"""

import math
from typing import List, Optional

import numpy as np
import pytest

from src.config import ProfileManager, TunableProfile, settings
from src.control import AdaptiveSpeedController, AutopilotController, RacingLinePlanner
from src.gui.widgets import compute_master_scaled_speeds
from src.simulation import SimCarInterface
from src.vision import (
    ColorAgnosticVisionPipeline,
    LaneSegment,
    LaneTrackingResult,
    RoadBoundaryObservation,
    SlopeAnalysis,
    VisionResult,
)


def _make_vision(
    near_slope: float = 0.0,
    far_slope: float = 0.0,
    curvature: float = 0.0,
    e_near: float = 0.0,
    e_far: float = 0.0,
    bend_metric: float = 0.0,
    boundary_visible: bool = True,
    left_border_x_norm: Optional[float] = -0.78,
    right_border_x_norm: Optional[float] = 0.78,
    front_wall_dist: float = 0.85,
    lane_width_m: float = 0.13,
    detected: bool = True,
) -> VisionResult:
    """Build a configurable synthetic VisionResult for racing-line unit tests.

    input: near_slope (float), far_slope (float), curvature (float), e_near (float), e_far (float), bend_metric (float), boundary_visible (bool), left_border_x_norm (Optional[float]), right_border_x_norm (Optional[float]), front_wall_dist (float), lane_width_m (float), detected (bool)
    output: VisionResult
    """
    mask = np.zeros((20, 20), dtype=np.uint8)
    pts = [(320, 340), (335, 290), (390, 235)] if detected else []
    side = settings.BOUNDARY_SIDE_LEFT if (left_border_x_norm is not None) else settings.BOUNDARY_SIDE_RIGHT
    return VisionResult(
        frame_width=640,
        frame_height=360,
        roi_y_start=180,
        detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
        polarity_setting=settings.POLARITY_AUTO,
        road_luminance=185.0,
        tracking=LaneTrackingResult(
            detected=detected,
            using_turn_memory=False,
            confidence=0.92 if detected else 0.0,
            center_points=pts,
            dashed_points=pts,
            near_dashed_valid=detected,
        ),
        slope=SlopeAnalysis(
            segments=[LaneSegment((320, 340), (335, 290), near_slope, 50.0)] if detected else [],
            near_slope=near_slope,
            far_slope=far_slope,
            curvature=curvature,
            lateral_error=e_near,
            target_point=(335, 290) if detected else None,
            near_lateral_error=e_near,
            far_lateral_error=e_far,
            bend_metric=bend_metric,
            curvature_delta=far_slope - near_slope,
            cross_track_error_m=e_near * max(0.01, abs(lane_width_m) if math.isfinite(lane_width_m) else 0.1) * 0.5,
        ),
        debug_mask=mask,
        processing_ms=4.0,
        boundary=RoadBoundaryObservation(
            boundary_visible=boundary_visible,
            boundary_side=side,
            left_border_x_norm=left_border_x_norm,
            right_border_x_norm=right_border_x_norm,
            front_wall_distance_norm=front_wall_dist,
        ),
        estimated_lane_width_m=lane_width_m,
    )


class TestF1RacingLineCorneringAndSafety:
    """Verifies all 4 F1 racing-line phases, safety clamps, glitch immunity, and exception resilience.

    input: synthetic corner sequences, adversarial corrupted inputs, and closed-loop simulations
    output: pytest pass/fail assertions
    """

    @pytest.mark.parametrize("turn_sign", [1, -1], ids=["right_turn", "left_turn"])
    def test_01_wide_in_before_right_and_left_turns_without_early_apex_dive(self, turn_sign: int) -> None:
        """Verify sharp upcoming RIGHT/LEFT turns trigger APPROACH_OUTSIDE wide-in and proactive slow-in.

        input: self, turn_sign (int) +1 for RIGHT turn, -1 for LEFT turn
        output: None
        """
        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)

        # Warm up on calm straightaway at cruise speed
        straight_v = _make_vision(near_slope=0.0, far_slope=0.0, curvature=0.0, e_near=0.0, e_far=0.0)
        for _ in range(8):
            cmd_str = auto.compute_command(straight_v, dt=settings.SIM_DT_SEC)
        assert auto.active_racing_line_phase == settings.RACING_LINE_PHASE_STRAIGHT
        assert abs(auto.active_apex_hug_offset) < 1e-3

        # Sharp turn appears in far preview while near road is still straight
        approach_v = _make_vision(
            near_slope=0.04 * turn_sign,
            far_slope=0.72 * turn_sign,
            curvature=0.72 * turn_sign,
            e_near=0.0,
            e_far=0.56 * turn_sign,
            bend_metric=0.68,
            left_border_x_norm=-0.80,
            right_border_x_norm=0.80,
            lane_width_m=0.13,
        )
        for _ in range(6):
            cmd_app = auto.compute_command(approach_v, dt=settings.SIM_DT_SEC)

        plan = auto.last_racing_line_plan
        assert plan.phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
        # Offset MUST move toward OUTSIDE (-turn_sign): negative (LEFT) before RIGHT turn, positive (RIGHT) before LEFT turn
        assert (plan.lateral_offset * float(turn_sign)) < -0.05
        assert plan.early_efar_scale < 1.0
        # Proactive Slow-In reduces speed BEFORE heavy turn-in
        assert cmd_app.speed_pct < cmd_str.speed_pct

    @pytest.mark.parametrize("turn_sign", [1, -1], ids=["right_turn_outer_left", "left_turn_outer_right"])
    def test_02_outer_border_safety_clamp_prevents_crossing_outer_line(self, turn_sign: int) -> None:
        """Verify wide-in offset clamps strictly to zero when car is already near the outer solid border.

        input: self, turn_sign (int)
        output: None
        """
        planner = RacingLinePlanner()
        # Outer wall is right next to the car (clearance 0.20 < hard margin + live latency boost)
        left_b = -0.20 if turn_sign > 0 else -0.85
        right_b = 0.85 if turn_sign > 0 else 0.20
        for _ in range(6):
            plan = planner.update(
                near_slope=0.05 * turn_sign,
                far_slope=0.75 * turn_sign,
                curvature=0.75 * turn_sign,
                near_error=0.0,
                far_error=0.55 * turn_sign,
                boundary_visible=True,
                left_border_x_norm=left_b,
                right_border_x_norm=right_b,
                lane_width_m=0.13,
                is_live_rc=True,
                latency_ms=170.0,
            )
        assert plan.phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
        assert plan.outer_wall_clamped is True
        assert abs(plan.lateral_offset) < 1e-4

    def test_03_blind_wall_fail_safe_zeroes_wide_in_when_outer_border_missing(self) -> None:
        """Verify occluded or missing outer border disables wide-in offset completely (zero blind drift).

        input: self
        output: None
        """
        planner = RacingLinePlanner()
        # Approaching a RIGHT turn, but left (outer) border is None/occluded
        for _ in range(6):
            plan_missing = planner.update(
                near_slope=0.04,
                far_slope=0.75,
                curvature=0.72,
                near_error=0.0,
                far_error=0.55,
                boundary_visible=True,
                left_border_x_norm=None,
                right_border_x_norm=0.75,
                lane_width_m=0.13,
                is_live_rc=True,
            )
        assert plan_missing.outer_wall_clamped is True
        assert abs(plan_missing.lateral_offset) < 1e-4

        # Also verify boundary_visible=False -> strictly 0.0
        planner.reset()
        for _ in range(6):
            plan_blind = planner.update(
                near_slope=0.04,
                far_slope=0.75,
                curvature=0.72,
                near_error=0.0,
                far_error=0.55,
                boundary_visible=False,
                left_border_x_norm=-0.85,
                right_border_x_norm=0.85,
                lane_width_m=0.13,
                is_live_rc=True,
            )
        assert plan_blind.outer_wall_clamped is True
        assert abs(plan_blind.lateral_offset) < 1e-4

    def test_04_late_apex_inner_border_protection_and_monotonic_turn_steering(self) -> None:
        """Verify late apex respects inner wall safety margin and wheel never counter-steers mid-turn.

        input: self
        output: None
        """
        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)

        # Enter committed RIGHT turn with open inner border
        open_turn = _make_vision(
            near_slope=0.45,
            far_slope=0.68,
            curvature=0.62,
            e_near=-0.20,
            e_far=0.58,
            bend_metric=0.72,
            left_border_x_norm=-0.80,
            right_border_x_norm=0.75,
            lane_width_m=0.13,
        )
        wheels: List[float] = []
        for _ in range(7):
            cmd = auto.compute_command(open_turn, dt=settings.SIM_DT_SEC)
            wheels.append(cmd.wheel_pct)
        assert auto.active_racing_line_phase == settings.RACING_LINE_PHASE_LATE_APEX_TURN
        assert min(wheels) > settings.WHEEL_PERCENT_CENTER
        assert wheels[-1] > 70.0

        # Inner border moves dangerously close -> late-apex inside shift MUST clamp safely to 0.0
        planner = RacingLinePlanner()
        for _ in range(6):
            plan_open = planner.update(
                near_slope=0.50,
                far_slope=0.68,
                curvature=0.62,
                near_error=0.05,
                far_error=0.52,
                boundary_visible=True,
                left_border_x_norm=-0.75,
                right_border_x_norm=0.78,
                lane_width_m=0.13,
                is_live_rc=True,
            )
        assert plan_open.lateral_offset > 0.03

        for _ in range(10):
            plan_tight = planner.update(
                near_slope=0.50,
                far_slope=0.68,
                curvature=0.62,
                near_error=0.05,
                far_error=0.52,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.22,
                lane_width_m=0.13,
                is_live_rc=True,
            )
        assert plan_tight.inner_wall_clamped is True
        assert plan_tight.lateral_offset < plan_open.lateral_offset * 0.25

    def test_05_slow_in_fast_out_speed_gating_on_steering_unwind(self) -> None:
        """Verify speed drops before turn-in and fast-out acceleration waits until steering unwinds.

        input: self
        output: None
        """
        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)

        straight_v = _make_vision(near_slope=0.0, far_slope=0.0, curvature=0.0, e_near=0.0, e_far=0.0)
        for _ in range(12):
            cmd_str = auto.compute_command(straight_v, dt=settings.SIM_DT_SEC)

        # Slow-In during APPROACH_OUTSIDE before peak steering deflection
        approach_v = _make_vision(
            near_slope=0.05,
            far_slope=0.72,
            curvature=0.72,
            e_near=0.0,
            e_far=0.55,
            bend_metric=0.70,
            left_border_x_norm=-0.80,
            right_border_x_norm=0.80,
        )
        for _ in range(5):
            cmd_app = auto.compute_command(approach_v, dt=settings.SIM_DT_SEC)
        assert cmd_app.speed_pct < cmd_str.speed_pct

        # Committed sharp corner -> high steering deflection, controlled corner speed
        turn_v = _make_vision(
            near_slope=0.55,
            far_slope=0.72,
            curvature=0.72,
            e_near=-0.10,
            e_far=0.62,
            bend_metric=0.82,
        )
        for _ in range(6):
            cmd_turn = auto.compute_command(turn_v, dt=settings.SIM_DT_SEC)
        assert cmd_turn.wheel_pct >= 90.0
        assert cmd_turn.speed_pct <= auto._profile.real_max_safe_corner_speed_pct + 0.5

        # Exit onto straight: throttle stays suppressed while steering unwinds, then accelerates cleanly
        exit_cmds = [auto.compute_command(straight_v, dt=settings.SIM_DT_SEC) for _ in range(18)]
        assert exit_cmds[0].speed_pct <= auto._profile.real_max_safe_corner_speed_pct + 1.0
        assert abs(exit_cmds[-1].wheel_pct - settings.WHEEL_PERCENT_CENTER) <= 5.0
        assert exit_cmds[-1].speed_pct > exit_cmds[0].speed_pct

    @pytest.mark.parametrize("first_dir", [1, -1], ids=["right_then_left", "left_then_right"])
    def test_06_s_curve_sacrifice_suppresses_unwind_and_positions_outside_for_turn_2(self, first_dir: int) -> None:
        """Verify S-curve sacrifice holds Turn-1 inside (= Turn-2 outside) and suppresses exit accel.

        input: self, first_dir (int) +1 for R->L, -1 for L->R
        output: None
        """
        planner = RacingLinePlanner()
        # 1. Establish Turn 1 in LATE_APEX_TURN
        for _ in range(5):
            planner.update(
                near_slope=0.48 * first_dir,
                far_slope=0.62 * first_dir,
                curvature=0.62 * first_dir,
                near_error=0.0,
                far_error=0.52 * first_dir,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.80,
                lane_width_m=0.13,
                is_live_rc=True,
            )
        assert planner.phase == settings.RACING_LINE_PHASE_LATE_APEX_TURN

        # 2. Opposite Turn 2 appears in far preview (>= 2 frames confirmed) -> S-curve sacrifice activates
        opp = -first_dir
        for _ in range(4):
            plan_sc = planner.update(
                near_slope=0.20 * first_dir,
                far_slope=0.65 * opp,
                curvature=0.55 * opp,
                near_error=0.0,
                far_error=0.55 * opp,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.80,
                lane_width_m=0.13,
                is_live_rc=True,
            )
        assert plan_sc.phase == settings.RACING_LINE_PHASE_EXIT_OR_CHAIN
        assert plan_sc.s_curve_sacrifice_active is True
        assert plan_sc.suppress_exit_accel is True
        # Offset stays on Turn-1 inside (+first_dir) == Turn-2 outside (-opp)!
        assert (plan_sc.lateral_offset * float(first_dir)) > 0.04

    def test_07_180_sub_radius_hairpin_wide_in_and_full_lock_continuity(self) -> None:
        """Verify 180-deg sub-radius hairpin uses wide-in + continuous 100% full lock without STABILIZE.

        input: self
        output: None
        """
        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)

        # 1. Pre-turn wide-in on approach
        app_v = _make_vision(
            near_slope=0.05,
            far_slope=0.95,
            curvature=0.90,
            e_near=0.0,
            e_far=0.65,
            bend_metric=0.88,
            left_border_x_norm=-0.82,
            right_border_x_norm=0.82,
            lane_width_m=0.13,
        )
        for _ in range(5):
            auto.compute_command(app_v, dt=settings.SIM_DT_SEC)
        assert auto.active_apex_hug_offset < -0.05

        # 2. Sub-radius 180-deg hairpin (two consecutive 90-deg turns with brief mid-hairpin near dip)
        hp_1 = _make_vision(
            near_slope=0.78,
            far_slope=1.05,
            curvature=1.05,
            e_near=-0.10,
            e_far=0.72,
            bend_metric=0.95,
            left_border_x_norm=-0.82,
            right_border_x_norm=0.75,
        )
        hp_mid = _make_vision(
            near_slope=0.22,
            far_slope=0.92,
            curvature=0.90,
            e_near=-0.28,
            e_far=0.65,
            bend_metric=0.90,
            left_border_x_norm=-0.82,
            right_border_x_norm=0.70,
        )
        for v in ([hp_1] * 5) + ([hp_mid] * 4) + ([hp_1] * 4):
            cmd = auto.compute_command(v, dt=settings.SIM_DT_SEC)
            assert cmd.drive_state != settings.DRIVE_STATE_STABILIZE
            assert cmd.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MAX)

    def test_08_narrow_9cm_hand_drawn_lane_and_sudden_width_pinch_scale_safely(self) -> None:
        """Verify 9 cm narrow lane zeroes offsets and sudden width pinch retracts smoothly toward center.

        input: self
        output: None
        """
        planner = RacingLinePlanner()
        # Narrow 9.0 cm lane (< RACING_LINE_MIN_LANE_WIDTH_REAL_M = 0.095 m) -> strictly zero offset
        for _ in range(6):
            plan_narrow = planner.update(
                near_slope=0.04,
                far_slope=0.75,
                curvature=0.75,
                near_error=0.0,
                far_error=0.58,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.80,
                lane_width_m=0.09,
                is_live_rc=True,
            )
        assert abs(plan_narrow.lateral_offset) < 1e-4

        # Wide 13.0 cm lane builds wide-in offset, then sudden pinch to 9.0 cm retracts cleanly toward 0.0
        for _ in range(6):
            plan_wide = planner.update(
                near_slope=0.04,
                far_slope=0.75,
                curvature=0.75,
                near_error=0.0,
                far_error=0.58,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.80,
                lane_width_m=0.13,
                is_live_rc=True,
            )
        assert plan_wide.lateral_offset < -0.08

        prev_off = plan_wide.lateral_offset
        for _ in range(8):
            plan_pinched = planner.update(
                near_slope=0.04,
                far_slope=0.75,
                curvature=0.75,
                near_error=0.0,
                far_error=0.58,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.80,
                lane_width_m=0.09,
                is_live_rc=True,
            )
            assert abs(plan_pinched.lateral_offset - prev_off) <= settings.RACING_LINE_MAX_OFFSET_STEP_PER_FRAME + 1e-6
            prev_off = plan_pinched.lateral_offset
        assert abs(plan_pinched.lateral_offset) < abs(plan_wide.lateral_offset) * 0.25

    def test_09_fake_turn_kink_abort_decays_smoothly_without_steering_spike(self) -> None:
        """Verify aborting APPROACH_OUTSIDE on a fake kink decays smoothly to 0.0 without steering jerk.

        input: self
        output: None
        """
        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)

        app_v = _make_vision(
            near_slope=0.04,
            far_slope=0.70,
            curvature=0.70,
            e_near=0.0,
            e_far=0.52,
            bend_metric=0.68,
            left_border_x_norm=-0.80,
            right_border_x_norm=0.80,
        )
        for _ in range(5):
            last_cmd = auto.compute_command(app_v, dt=settings.SIM_DT_SEC)
        assert auto.active_racing_line_phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
        prev_off = auto.active_apex_hug_offset
        prev_wheel = last_cmd.wheel_pct

        # Kink disappears -> straight road resumes
        straight_v = _make_vision(near_slope=0.0, far_slope=0.0, curvature=0.0, e_near=0.0, e_far=0.0)
        max_dw = 0.0
        for _ in range(15):
            cmd = auto.compute_command(straight_v, dt=settings.SIM_DT_SEC)
            off = auto.active_apex_hug_offset
            assert abs(off - prev_off) <= settings.RACING_LINE_MAX_OFFSET_STEP_PER_FRAME + 1e-6
            max_dw = max(max_dw, abs(cmd.wheel_pct - prev_wheel))
            prev_off = off
            prev_wheel = cmd.wheel_pct

        assert auto.active_racing_line_phase == settings.RACING_LINE_PHASE_STRAIGHT
        assert abs(auto.active_apex_hug_offset) < 0.01
        assert max_dw <= 12.0

    def test_10_single_frame_vision_glitch_does_not_abort_turn_or_trigger_scurve(self) -> None:
        """Verify 1 bogus frame of opposite e_far mid-turn never flips phase or triggers S-curve sacrifice.

        input: self
        output: None
        """
        planner = RacingLinePlanner()
        for _ in range(5):
            planner.update(
                near_slope=0.50,
                far_slope=0.70,
                curvature=0.65,
                near_error=-0.15,
                far_error=0.58,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.75,
                lane_width_m=0.13,
                is_live_rc=True,
            )
        assert planner.phase == settings.RACING_LINE_PHASE_LATE_APEX_TURN

        # Inject 1 single corrupted/glitch frame with huge opposite e_far and far_slope
        glitch_plan = planner.update(
            near_slope=0.45,
            far_slope=-0.85,
            curvature=-0.75,
            near_error=-0.15,
            far_error=-0.80,
            boundary_visible=True,
            left_border_x_norm=-0.80,
            right_border_x_norm=0.75,
            lane_width_m=0.13,
            is_live_rc=True,
        )
        assert glitch_plan.phase == settings.RACING_LINE_PHASE_LATE_APEX_TURN
        assert glitch_plan.turn_direction == 1
        assert glitch_plan.s_curve_sacrifice_active is False

        # Normal RIGHT turn frame resumes cleanly
        resume_plan = planner.update(
            near_slope=0.48,
            far_slope=0.68,
            curvature=0.65,
            near_error=-0.15,
            far_error=0.55,
            boundary_visible=True,
            left_border_x_norm=-0.80,
            right_border_x_norm=0.75,
            lane_width_m=0.13,
            is_live_rc=True,
        )
        assert resume_plan.phase == settings.RACING_LINE_PHASE_LATE_APEX_TURN
        assert resume_plan.turn_direction == 1

    def test_11_corrupted_and_extreme_inputs_never_raise_or_emit_nan(self) -> None:
        """Verify NaN, Inf, negative lane widths, invalid dt, None borders, and stale frames fail safely.

        input: self
        output: None
        """
        planner = RacingLinePlanner()
        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)

        bad_cases = [
            (float("nan"), 0.5, 0.5, 0.0, 0.5, 0.13, 0.033, 0.0),
            (0.2, float("inf"), 0.5, 0.0, 0.5, 0.13, 0.033, 0.0),
            (0.2, 0.5, float("-inf"), float("nan"), float("inf"), 0.13, 0.033, 0.0),
            (0.1, 0.7, 0.7, 0.0, 0.6, 0.0, 0.033, 0.0),
            (0.1, 0.7, 0.7, 0.0, 0.6, -5.0, 0.033, 0.0),
            (0.1, 0.7, 0.7, 0.0, 0.6, float("nan"), 0.0, 0.0),
            (0.1, 0.7, 0.7, 0.0, 0.6, 0.13, -1.0, 0.0),
            (0.1, 0.7, 0.7, 0.0, 0.6, 0.13, float("nan"), 260.0),
        ]
        for ns, fs, curv, en, ef, lw, dt_v, age_ms in bad_cases:
            plan = planner.update(
                near_slope=ns,
                far_slope=fs,
                curvature=curv,
                near_error=en,
                far_error=ef,
                boundary_visible=True,
                left_border_x_norm=None,
                right_border_x_norm=float("nan"),
                lane_width_m=lw,
                is_live_rc=True,
                frame_age_ms=age_ms,
                dt=dt_v,
            )
            assert math.isfinite(plan.lateral_offset)
            assert math.isfinite(plan.speed_cap_factor)
            assert abs(plan.lateral_offset) <= settings.RACING_LINE_MAX_ABS_OFFSET

            vis = _make_vision(
                near_slope=ns,
                far_slope=fs,
                curvature=curv,
                e_near=en,
                e_far=ef,
                left_border_x_norm=None,
                right_border_x_norm=None,
                lane_width_m=lw,
            )
            cmd = auto.compute_command(vis, dt=dt_v, frame_age_ms=age_ms)
            assert math.isfinite(cmd.wheel_pct)
            assert math.isfinite(cmd.speed_pct)
            assert settings.WHEEL_PERCENT_MIN <= cmd.wheel_pct <= settings.WHEEL_PERCENT_MAX
            assert 0.0 <= cmd.speed_pct <= settings.SPEED_PERCENT_MAX

    @pytest.mark.parametrize(
        ("mode_label", "turbo", "realistic"),
        [
            ("default_white_mat", False, False),
            ("turbo_100", True, False),
            ("sim_to_real_170ms", False, True),
        ],
    )
    def test_12_closed_loop_multi_mode_zero_off_track_and_safe_wall_clearance(
        self,
        mode_label: str,
        turbo: bool,
        realistic: bool,
    ) -> None:
        """Verify Default, Turbo 100%, and 170ms Sim-to-Real complete clean laps with 0 off-track and safe border clearance.

        input: self, mode_label (str), turbo (bool), realistic (bool)
        output: None
        """
        _ = mode_label
        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        if turbo:
            cruise, max_spd, min_spd = compute_master_scaled_speeds(100.0)
            profile.target_cruise_speed_pct = cruise
            profile.max_straight_speed_pct = max_spd
            profile.min_curve_speed_pct = min_spd
        if realistic:
            profile.system_latency_ms = settings.SIM_REALISTIC_LATENCY_MS

        sim = SimCarInterface(theme_name="White Mat / Black Lines", realistic_mode=realistic)
        vis = ColorAgnosticVisionPipeline(profile=profile)
        auto = AutopilotController(
            profile=profile,
            initial_mode=settings.MODE_AUTONOMOUS,
            auto_recovery_enabled=True,
        )

        half_lane_m = settings.SIM_TRACK_LANE_WIDTH_M * 0.5
        max_steps = int(round(settings.RACE_DURATION_SEC / settings.SIM_DT_SEC))
        max_abs_cte = 0.0

        with sim:
            snap = sim.reset()
            for _ in range(max_steps):
                vr = vis.process(snap.fpv_frame, dt=settings.SIM_DT_SEC, build_debug_mask=False)
                cmd = auto.compute_command(
                    vision=vr,
                    dt=settings.SIM_DT_SEC,
                    is_off_track=snap.state.is_off_track,
                    off_track_side=snap.state.cross_track_error_m,
                )
                auto.apply_to_car(sim, cmd)
                snap = sim.step(dt=settings.SIM_DT_SEC)
                max_abs_cte = max(max_abs_cte, abs(snap.state.cross_track_error_m))
                if snap.state.laps_completed >= 1:
                    break

        min_wall_clearance_m = half_lane_m - max_abs_cte
        assert snap.state.laps_completed >= 1
        assert snap.state.off_track_violations == 0
        assert min_wall_clearance_m > 0.05

    def test_13_curvature_speed_law_monotonic_and_real_vs_sim_separation(self) -> None:
        """Verify v_max(kappa) = sqrt(a_lat_max / |kappa|) decreases monotonically from sweeper to hairpin and separates Real vs Sim.

        input: self
        output: None
        """
        v_straight_sim = AdaptiveSpeedController.compute_curvature_speed_limit_mps(0.05, is_live_rc=False)
        v_sweeper_sim = AdaptiveSpeedController.compute_curvature_speed_limit_mps(0.65, is_live_rc=False)
        v_90deg_sim = AdaptiveSpeedController.compute_curvature_speed_limit_mps(1.05, is_live_rc=False)
        v_hairpin_sim = AdaptiveSpeedController.compute_curvature_speed_limit_mps(1.45, is_live_rc=False)
        assert v_straight_sim >= v_sweeper_sim > v_90deg_sim > v_hairpin_sim > 0.0
        assert v_straight_sim <= settings.SIM_CAR_MAX_SPEED_MPS + settings.EPSILON_SAFE_DIV

        # Real mini-RC lateral grip limit is physically separated and strictly lower than simulator
        v_hairpin_real = AdaptiveSpeedController.compute_curvature_speed_limit_mps(8.7, is_live_rc=True)
        v_sweeper_real = AdaptiveSpeedController.compute_curvature_speed_limit_mps(2.0, is_live_rc=True)
        assert v_sweeper_real > v_hairpin_real > 0.0
        assert v_sweeper_real <= settings.REAL_CAR_MAX_SPEED_MPS + settings.EPSILON_SAFE_DIV
        assert v_hairpin_real < v_hairpin_sim

        # Non-finite curvature fails closed cleanly without raising
        v_nan = AdaptiveSpeedController.compute_curvature_speed_limit_mps(float("nan"), is_live_rc=False)
        assert math.isfinite(v_nan) and 0.0 <= v_nan <= settings.SIM_CAR_MAX_SPEED_MPS

    def test_14_kinematic_braking_distance_scales_with_speed_and_latency(self) -> None:
        """Verify kinematic braking distance d_brake strictly increases with entry speed and system latency.

        input: self
        output: None
        """
        d_slow_0ms = AdaptiveSpeedController.compute_braking_distance_m(1.2, 1.0, latency_ms=0.0, is_live_rc=False)
        d_fast_0ms = AdaptiveSpeedController.compute_braking_distance_m(2.3, 1.0, latency_ms=0.0, is_live_rc=False)
        d_fast_170ms = AdaptiveSpeedController.compute_braking_distance_m(
            2.3, 1.0, latency_ms=settings.SIM_REALISTIC_LATENCY_MS, is_live_rc=False
        )
        assert d_fast_0ms > d_slow_0ms > 0.0
        assert d_fast_170ms > d_fast_0ms
        expected_reaction = 2.3 * (settings.SIM_REALISTIC_LATENCY_MS * settings.F1_LATENCY_MS_TO_SEC)
        assert abs((d_fast_170ms - d_fast_0ms) - expected_reaction) < 1e-6

        # Real mini-RC braking distance also handles latency cleanly and never returns NaN
        d_real = AdaptiveSpeedController.compute_braking_distance_m(0.55, 0.25, latency_ms=170.0, is_live_rc=True)
        assert math.isfinite(d_real) and d_real > 0.0
        d_nan = AdaptiveSpeedController.compute_braking_distance_m(float("nan"), 0.5, latency_ms=float("inf"))
        assert math.isfinite(d_nan) and d_nan >= 0.0

    def test_15_friction_circle_throttle_coupling_and_fast_out_release(self) -> None:
        """Verify friction-circle budget decreases under steering lock and releases smoothly as wheel unwinds.

        input: self
        output: None
        """
        f_straight = AdaptiveSpeedController.compute_friction_circle_scale(0.0, is_live_rc=False)
        f_mild = AdaptiveSpeedController.compute_friction_circle_scale(0.25, is_live_rc=False)
        f_mid = AdaptiveSpeedController.compute_friction_circle_scale(0.60, is_live_rc=False)
        f_lock = AdaptiveSpeedController.compute_friction_circle_scale(1.0, is_live_rc=False)
        assert f_straight == 1.0
        assert f_straight > f_mild > f_mid >= f_lock >= settings.F1_FRICTION_MIN_GRIP_SIM

        # Progressive unwind (0.85 -> 0.45 -> 0.10) monotonically increases throttle authority
        unwind_scales = [
            AdaptiveSpeedController.compute_friction_circle_scale(s, is_live_rc=False)
            for s in (0.85, 0.45, 0.10)
        ]
        assert unwind_scales[0] < unwind_scales[1] < unwind_scales[2]

        # Real-car friction floor stays strictly respected
        f_real_lock = AdaptiveSpeedController.compute_friction_circle_scale(1.0, is_live_rc=True)
        assert f_real_lock == settings.F1_FRICTION_MIN_GRIP_REAL

    def test_16_corner_type_classification_v_line_u_line_and_scurve(self) -> None:
        """Verify RacingLinePlanner distinguishes STRAIGHT, SWEEPER (U-line), HAIRPIN (V-line), and S_CURVE.

        input: self
        output: None
        """
        planner = RacingLinePlanner()
        plan_straight = planner.update(
            near_slope=0.02,
            far_slope=0.02,
            curvature=0.02,
            near_error=0.0,
            far_error=0.02,
            boundary_visible=True,
            left_border_x_norm=-0.80,
            right_border_x_norm=0.80,
            lane_width_m=1.05,
            is_live_rc=False,
        )
        assert plan_straight.corner_type == settings.CORNER_TYPE_STRAIGHT

        # Gentle medium sweeper -> U-Line SWEEPER classification
        plan_sweeper = planner.update(
            near_slope=0.12,
            far_slope=0.35,
            curvature=0.35,
            near_error=0.0,
            far_error=0.30,
            boundary_visible=True,
            left_border_x_norm=-0.80,
            right_border_x_norm=0.80,
            lane_width_m=1.05,
            is_live_rc=False,
        )
        assert plan_sweeper.corner_type == settings.CORNER_TYPE_SWEEPER
        assert plan_sweeper.lateral_offset > 0.0

        # Sharp hairpin approach -> HAIRPIN classification with Wide-In outside bias (< 0 for RIGHT turn)
        planner.reset()
        plan_hairpin = planner.update(
            near_slope=0.10,
            far_slope=0.85,
            curvature=0.82,
            near_error=0.0,
            far_error=0.65,
            boundary_visible=True,
            left_border_x_norm=-0.80,
            right_border_x_norm=0.80,
            lane_width_m=1.05,
            queued_dir=1,
            is_live_rc=False,
        )
        assert plan_hairpin.corner_type == settings.CORNER_TYPE_HAIRPIN
        assert plan_hairpin.lateral_offset < 0.0

        # Confirmed opposite far turn inside an active RIGHT turn -> S_CURVE sacrifice
        for _ in range(3):
            planner.update(
                near_slope=0.45,
                far_slope=0.70,
                curvature=0.75,
                near_error=0.0,
                far_error=0.55,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.80,
                lane_width_m=1.05,
                committed_turn_dir=1,
                is_live_rc=False,
            )
        for _ in range(settings.RACING_LINE_SCURVE_CONFIRM_FRAMES):
            plan_scurve = planner.update(
                near_slope=0.35,
                far_slope=-0.65,
                curvature=-0.50,
                near_error=0.0,
                far_error=-0.50,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.80,
                lane_width_m=1.05,
                committed_turn_dir=1,
                is_live_rc=False,
            )
        assert plan_scurve.corner_type == settings.CORNER_TYPE_SCURVE
        assert plan_scurve.s_curve_sacrifice_active is True

    def test_17_closed_loop_f1_speed_over_5_laps_per_min_zero_off_track(self) -> None:
        """Verify closed-loop F1 autonomous speed achieves >= 5.0 laps/min (<= 12.0 s/lap) across multiple consecutive laps with 0 off-track.

        input: self
        output: None
        """
        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        sim = SimCarInterface(theme_name="Dark Asphalt / White Lines", realistic_mode=False)
        vis = ColorAgnosticVisionPipeline(profile=profile)
        auto = AutopilotController(
            profile=profile,
            initial_mode=settings.MODE_AUTONOMOUS,
            auto_recovery_enabled=True,
        )

        half_lane_m = settings.SIM_TRACK_LANE_WIDTH_M * 0.5
        max_steps = int(round(settings.RACE_DURATION_SEC / settings.SIM_DT_SEC))
        max_abs_cte = 0.0

        with sim:
            snap = sim.reset()
            for _ in range(max_steps):
                vr = vis.process(snap.fpv_frame, dt=settings.SIM_DT_SEC, build_debug_mask=False)
                cmd = auto.compute_command(
                    vision=vr,
                    dt=settings.SIM_DT_SEC,
                    is_off_track=snap.state.is_off_track,
                    off_track_side=snap.state.cross_track_error_m,
                )
                auto.apply_to_car(sim, cmd)
                snap = sim.step(dt=settings.SIM_DT_SEC)
                max_abs_cte = max(max_abs_cte, abs(snap.state.cross_track_error_m))
                if snap.state.laps_completed >= 3:
                    break

        best_lap_sec = snap.state.best_lap_time_sec or 999.0
        min_wall_clearance_m = half_lane_m - max_abs_cte
        assert snap.state.laps_completed >= 3
        assert best_lap_sec <= 12.0
        assert (60.0 / best_lap_sec) >= 5.0
        assert snap.state.off_track_violations == 0
        assert min_wall_clearance_m > 0.08

    def test_18_sweeping_diagonal_wall_never_mislabels_side_or_creates_negative_right_border(
        self,
    ) -> None:
        """Verify sweeping '/' left outer corner border touching right frame edge never flips to Wall: RIGHT.

        input: self
        output: None
        """
        import cv2
        from src.vision.boundary_observer import RoadBoundaryObserver
        from src.vision.preprocessor import PreprocessOutput

        roi_h, roi_w = 180, 320
        road_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        marking_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)

        # Paint open pink road below/right of a sweeping '/' left outer wall that touches right frame edge
        pts_road = np.array(
            [[0, roi_h - 1], [15, roi_h - 25], [roi_w - 1, 25], [roi_w - 1, roi_h - 1]],
            dtype=np.int32,
        )
        cv2.fillPoly(road_mask, [pts_road], 255)
        cv2.line(marking_mask, (15, roi_h - 25), (roi_w - 1, 25), 255, thickness=8)

        pre = PreprocessOutput(
            roi_y_start=180,
            roi_y_end=360,
            roi_gray=np.full((roi_h, roi_w), 180, dtype=np.uint8),
            roi_clahe=np.full((roi_h, roi_w), 180, dtype=np.uint8),
            road_mask=road_mask,
            marking_mask=marking_mask,
            edge_mask=marking_mask,
            border_marking_mask=marking_mask,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            road_luminance=180.0,
            scale_x=2.0,
            scale_y=1.0,
        )
        obs = RoadBoundaryObserver.observe(pre=pre, frame_width=640)
        assert obs.boundary_visible is True
        assert obs.boundary_side == settings.BOUNDARY_SIDE_LEFT
        assert obs.open_corridor_bias > 0.0
        assert (
            obs.right_border_x_norm is None
            or obs.right_border_x_norm >= -settings.BOUNDARY_WRONG_SIDE_MAX_NORM
        )

    def test_19_live_rc_wide_in_before_right_and_left_turns_even_when_inside_center(
        self,
    ) -> None:
        """Verify Live RC APPROACH_OUTSIDE shifts to the OPPOSITE side of the turn even from slightly inside centerline.

        input: self
        output: None
        """
        planner = RacingLinePlanner()
        # Approaching a LEFT turn (-1) while slightly left of dash center (eN = +0.25) -> MUST shift RIGHT (+offset)!
        for _ in range(4):
            plan_left = planner.update(
                near_slope=-0.12,
                far_slope=-0.62,
                curvature=-0.55,
                near_error=0.25,
                far_error=-0.50,
                boundary_visible=True,
                left_border_x_norm=-0.80,
                right_border_x_norm=0.88,
                lane_width_m=0.11,
                is_live_rc=True,
            )
        assert plan_left.phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
        assert plan_left.lateral_offset > 0.05

        # Mirrored: approaching a RIGHT turn (+1) while slightly right of center (eN = -0.25) -> MUST shift LEFT (-offset)!
        planner.reset()
        for _ in range(4):
            plan_right = planner.update(
                near_slope=0.12,
                far_slope=0.62,
                curvature=0.55,
                near_error=-0.25,
                far_error=0.50,
                boundary_visible=True,
                left_border_x_norm=-0.88,
                right_border_x_norm=0.80,
                lane_width_m=0.11,
                is_live_rc=True,
            )
        assert plan_right.phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
        assert plan_right.lateral_offset < -0.05

    def test_20_live_rc_continuous_full_lock_hold_through_chained_turns_until_verified_straight(
        self,
    ) -> None:
        """Verify Live RC holds continuous 100%/0% full lock across chained turns and noisy frames until 3 verified straight frames.

        input: self
        output: None
        """
        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)

        # 1. Enter sharp RIGHT hairpin -> snaps to 100.0% full lock
        turn_vis = _make_vision(
            near_slope=0.45,
            far_slope=0.85,
            curvature=0.82,
            e_near=0.10,
            e_far=0.72,
            bend_metric=0.75,
            left_border_x_norm=-0.85,
            right_border_x_norm=0.85,
            lane_width_m=0.11,
        )
        for _ in range(4):
            cmd = auto.compute_command(turn_vis, dt=settings.SIM_DT_SEC)
        assert cmd.wheel_pct >= 99.0

        # 2. Mid-turn dip (eN=-0.45 inside, eF dips to +0.05, plus 1-frame noisy right border glitch R=0.20)
        #    MUST HOLD 100.0% continuously without relaxing to 50% or flipping left!
        dip_vis = _make_vision(
            near_slope=0.30,
            far_slope=0.35,
            curvature=0.35,
            e_near=-0.45,
            e_far=0.05,
            bend_metric=0.40,
            left_border_x_norm=-0.90,
            right_border_x_norm=0.20,
            lane_width_m=0.11,
        )
        cmd_dip = auto.compute_command(dip_vis, dt=settings.SIM_DT_SEC)
        assert cmd_dip.wheel_pct >= 99.0

        # 3. Single straight frame must NOT prematurely break lock
        straight_vis = _make_vision(
            near_slope=0.02,
            far_slope=0.03,
            curvature=0.02,
            e_near=0.0,
            e_far=0.02,
            bend_metric=0.02,
            left_border_x_norm=-0.85,
            right_border_x_norm=0.85,
            lane_width_m=0.11,
        )
        cmd_str1 = auto.compute_command(straight_vis, dt=settings.SIM_DT_SEC)
        assert cmd_str1.wheel_pct >= 95.0

        # 4. Sustained verified straight (>= 2 dashes straight for consecutive frames) cleanly releases lock to ~50%
        for _ in range(settings.LIVE_LOCK_EXIT_STRAIGHT_FRAMES + 6):
            cmd_exit = auto.compute_command(straight_vis, dt=settings.SIM_DT_SEC)
        assert 40.0 <= cmd_exit.wheel_pct <= 60.0

    def test_21_live_rc_physical_wide_in_steers_outside_before_turn_and_master_speed_scales_corners(
        self,
    ) -> None:
        """Verify Live-RC APPROACH_OUTSIDE physically steers left before right turns (and vice versa) and scales real speeds.

        input: none
        output: None
        """
        from src.gui.widgets.tuning_panel import compute_real_master_scaled_speeds

        c50, mx50, mn50, cap50 = compute_real_master_scaled_speeds(50.0)
        c60, mx60, mn60, cap60 = compute_real_master_scaled_speeds(60.0)
        assert mx50 > c50 > cap50 >= mn50 >= 30.0
        assert cap60 >= 48.0 and mx60 >= 80.0

        profile = TunableProfile(
            real_target_cruise_speed_pct=c60,
            real_max_straight_speed_pct=mx60,
            real_min_curve_speed_pct=mn60,
            real_max_safe_corner_speed_pct=cap60,
        )
        auto = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)

        # Approaching a sharp RIGHT turn while centered on straight -> physically steers LEFT (<44%)!
        right_approach = _make_vision(
            near_slope=0.05,
            far_slope=0.45,
            curvature=0.45,
            e_near=0.08,
            e_far=0.62,
            bend_metric=0.54,
            left_border_x_norm=-0.92,
            right_border_x_norm=0.92,
            lane_width_m=0.11,
        )
        min_wheel_r = 100.0
        for _ in range(3):
            cmd_r = auto.compute_command(right_approach, dt=settings.SIM_DT_SEC)
            min_wheel_r = min(min_wheel_r, cmd_r.wheel_pct)
        assert auto.active_racing_line_phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
        assert min_wheel_r < 44.0

        # Approaching a sharp LEFT turn while centered on straight -> physically steers RIGHT (>56%)!
        auto.reset()
        left_approach = _make_vision(
            near_slope=-0.05,
            far_slope=-0.45,
            curvature=-0.45,
            e_near=-0.08,
            e_far=-0.62,
            bend_metric=0.54,
            left_border_x_norm=-0.92,
            right_border_x_norm=0.92,
            lane_width_m=0.11,
        )
        max_wheel_l = 0.0
        for _ in range(3):
            cmd_l = auto.compute_command(left_approach, dt=settings.SIM_DT_SEC)
            max_wheel_l = max(max_wheel_l, cmd_l.wheel_pct)
        assert auto.active_racing_line_phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
        assert max_wheel_l > 56.0

    def test_22_live_rc_high_speed_latency_lead_early_turn_in_inside_apex_and_no_wrong_way_flip(
        self,
    ) -> None:
        """Verify 80% speed + 200ms latency triggers early turn-in, inside apex hug, and zero wrong-way lock flips.

        input: self
        output: None
        """
        from src.gui.widgets.tuning_panel import compute_real_master_scaled_speeds

        c80, mx80, mn80, cap80 = compute_real_master_scaled_speeds(80.0)
        assert mx80 >= 95.0
        assert cap80 <= settings.REAL_MASTER_CORNER_CAP_MAX_PCT
        assert mn80 <= cap80

        profile = TunableProfile(
            real_target_cruise_speed_pct=c80,
            real_max_straight_speed_pct=mx80,
            real_min_curve_speed_pct=mn80,
            real_max_safe_corner_speed_pct=cap80,
            real_car_latency_ms=200.0,
        )
        auto = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)

        # 1. Cruise straight at 80% speed, then sharp right turn appears ahead (mimics recording f0212)
        straight_v = _make_vision(near_slope=0.0, far_slope=0.0, curvature=0.0, e_near=0.0, e_far=0.0)
        for _ in range(10):
            auto.compute_command(straight_v, dt=settings.SIM_DT_SEC)

        sharp_right_ahead = _make_vision(
            near_slope=0.15,
            far_slope=0.72,
            curvature=0.70,
            e_near=0.21,
            e_far=0.90,
            bend_metric=0.60,
            left_border_x_norm=-0.68,
            right_border_x_norm=0.72,
            lane_width_m=0.11,
        )
        cmd_entry = auto.compute_command(sharp_right_ahead, dt=settings.SIM_DT_SEC)
        assert cmd_entry.wheel_pct >= 90.0
        assert cmd_entry.speed_pct <= cap80 + 0.5

        # 2. Inside LATE_APEX_TURN on standard/sharp corners (curv < sub-radius hairpin), planner MUST pull toward INSIDE apex (+turn_dir)!
        planner = RacingLinePlanner()
        for _ in range(5):
            plan_in = planner.update(
                near_slope=0.50,
                far_slope=0.72,
                curvature=0.72,
                near_error=0.08,
                far_error=0.68,
                boundary_visible=True,
                left_border_x_norm=-0.82,
                right_border_x_norm=0.80,
                lane_width_m=0.11,
                is_live_rc=True,
                latency_ms=200.0,
                speed_mps=0.58,
            )
        assert plan_in.phase == settings.RACING_LINE_PHASE_LATE_APEX_TURN
        assert plan_in.lateral_offset > 0.08

        # 3. Mid-turn latency yaw subtraction (tiny/negative near_slope while e_far=+0.86 RIGHT)
        #    MUST NEVER flip full lock to 0.0% LEFT (mimics recording f539..f545)!
        yaw_dip_v = _make_vision(
            near_slope=0.08,
            far_slope=0.65,
            curvature=0.62,
            e_near=0.49,
            e_far=0.86,
            bend_metric=0.44,
            left_border_x_norm=-0.65,
            right_border_x_norm=None,
            front_wall_dist=0.32,
            lane_width_m=0.11,
        )
        for _ in range(5):
            cmd_hold = auto.compute_command(yaw_dip_v, dt=settings.SIM_DT_SEC)
            assert cmd_hold.wheel_pct >= 95.0

