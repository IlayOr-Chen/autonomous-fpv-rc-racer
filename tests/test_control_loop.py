"""Unit tests for PID steering, adaptive speed control, and AutopilotController.

Description:
    Validates proportional/integral/derivative math, anti-windup clamping,
    curvature feedforward, strict [0, 100]% output bounds, adaptive straight
    acceleration vs. corner braking, manual keyboard driving, mode transitions,
    and emergency stop dispatch to ``CarInterface``.
"""

from typing import List, Tuple

import pytest

from src.config import TunableProfile, settings
from src.control import (
    AdaptiveSpeedController,
    AutopilotController,
    DrivingStateMachine,
    HybridStanleyPurePursuitController,
    ManualInputState,
    PIDSteeringController,
)
from src.gui.widgets import compute_master_scaled_speeds
from src.hardware import CarInterface, UDPProtocol
from src.vision import (
    ColorAgnosticVisionPipeline,
    LaneSegment,
    LaneTrackingResult,
    SlopeAnalysis,
    VisionResult,
)


class StubCar(CarInterface):
    """Lightweight in-memory CarInterface stub capturing commands and stops.

    Description:
        Used to verify ``AutopilotController.apply_to_car`` dispatches regular
        control packets and emergency stop calls accurately.
    """

    def __init__(self) -> None:
        """Initialize stub recording buffers.

        Description:
            Tracks received commands, emergency stop invocations, and state.

        Args:
            None.

        Returns:
            None.
        """
        self._connected: bool = True
        self.commands: List[Tuple[float, float, bool]] = []
        self.emergency_stops: int = 0

    def connect(self) -> None:
        """Mark stub car as connected.

        Description:
            Implements ``CarInterface.connect``.

        Args:
            None.

        Returns:
            None.
        """
        self._connected = True

    def send_control(
        self,
        wheel_pct: float,
        speed_pct: float,
        allow_reverse: bool = False,
    ) -> None:
        """Record an applied control command.

        Description:
            Implements ``CarInterface.send_control``.

        Args:
            wheel_pct (float): Steering percentage.
            speed_pct (float): Speed percentage.
            allow_reverse (bool): Reverse permission flag.

        Returns:
            None.
        """
        self.commands.append((wheel_pct, speed_pct, allow_reverse))

    def emergency_stop(self) -> None:
        """Record an emergency stop call and apply neutral stop+center.

        Description:
            Implements ``CarInterface.emergency_stop``.

        Args:
            None.

        Returns:
            None.
        """
        self.emergency_stops += 1
        self.commands.append(
            (settings.WHEEL_PERCENT_CENTER, settings.SPEED_PERCENT_MIN, False)
        )

    def disconnect(self) -> None:
        """Mark stub car as disconnected.

        Description:
            Implements ``CarInterface.disconnect``.

        Args:
            None.

        Returns:
            None.
        """
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """Return stub connection status.

        Description:
            Implements ``CarInterface.is_connected``.

        Args:
            None.

        Returns:
            bool: Connected flag.
        """
        return self._connected

    def get_last_command(self) -> Tuple[float, float]:
        """Return the last recorded (wheel_pct, speed_pct).

        Description:
            Implements ``CarInterface.get_last_command``.

        Args:
            None.

        Returns:
            Tuple[float, float]: Latest command or neutral center/stop.
        """
        if not self.commands:
            return (settings.WHEEL_PERCENT_CENTER, settings.SPEED_PERCENT_MIN)
        wheel, speed, _ = self.commands[-1]
        return (wheel, speed)


class TestPIDSteeringController:
    """Verifies PID + curvature feedforward steering behavior and clamping.

    Description:
        Tests zero error, directional symmetry, integral windup protection,
        derivative damping without startup kick, and strict [0, 100]% bounds.
    """

    def test_zero_error_and_zero_curvature_outputs_exact_center(self) -> None:
        """Verify centered straight lane produces exactly 50.0% steering.

        Description:
            Confirms neutral straight-ahead equilibrium with zero PID terms.

        Args:
            None.

        Returns:
            None.
        """
        pid = PIDSteeringController()
        wheel, p, i, d, ff = pid.compute(lateral_error=0.0, curvature=0.0, dt=0.033)
        assert wheel == pytest.approx(50.0)
        assert (p, i, d, ff) == (0.0, 0.0, 0.0, 0.0)

    def test_steering_direction_symmetry_and_clamping(self) -> None:
        """Verify positive error steers right (>50%), negative left (<50%), clamped [0, 100].

        Description:
            Checks directional signs and extreme saturation bounds.

        Args:
            None.

        Returns:
            None.
        """
        profile = TunableProfile(pid_kp=40.0, pid_ki=0.0, pid_kd=0.0, curvature_ff_gain=25.0)
        pid_right = PIDSteeringController(profile)
        wheel_r, *_ = pid_right.compute(lateral_error=0.5, curvature=0.2, dt=0.033)
        assert wheel_r == pytest.approx(50.0 + 20.0 + 5.0)

        pid_left = PIDSteeringController(profile)
        wheel_l, *_ = pid_left.compute(lateral_error=-0.5, curvature=-0.2, dt=0.033)
        assert wheel_l == pytest.approx(50.0 - 20.0 - 5.0)

        # Extreme error + curvature must clamp strictly to [0, 100]
        pid_sat = PIDSteeringController(TunableProfile(pid_kp=90.0, curvature_ff_gain=50.0))
        w_max, *_ = pid_sat.compute(lateral_error=1.0, curvature=1.0, dt=0.033)
        w_min, *_ = pid_sat.compute(lateral_error=-1.0, curvature=-1.0, dt=0.033)
        assert w_max == settings.WHEEL_PERCENT_MAX
        assert w_min == settings.WHEEL_PERCENT_MIN

    def test_integral_anti_windup_and_reset(self) -> None:
        """Verify integral accumulator clamps at PID_INTEGRAL_CLAMP and resets cleanly.

        Description:
            Feeds sustained maximum error for many steps and verifies windup
            ceiling enforcement and zeroing upon ``reset()``.

        Args:
            None.

        Returns:
            None.
        """
        pid = PIDSteeringController(TunableProfile(pid_kp=0.0, pid_ki=1.0, pid_kd=0.0, curvature_ff_gain=0.0))
        for _ in range(300):
            pid.compute(lateral_error=1.0, curvature=0.0, dt=0.2)
        assert pid.integral_state == pytest.approx(settings.PID_INTEGRAL_CLAMP)

        pid.reset()
        assert pid.integral_state == 0.0

    def test_derivative_has_no_startup_kick_and_responds_to_error_change(self) -> None:
        """Verify first step produces zero derivative and subsequent step damps change.

        Description:
            Ensures clean startup without derivative spike followed by non-zero
            derivative response when error changes between ticks.

        Args:
            None.

        Returns:
            None.
        """
        pid = PIDSteeringController(TunableProfile(pid_kp=0.0, pid_ki=0.0, pid_kd=10.0, curvature_ff_gain=0.0))
        _, _, _, d1, _ = pid.compute(lateral_error=0.4, curvature=0.0, dt=0.05)
        assert d1 == pytest.approx(0.0)

        _, _, _, d2, _ = pid.compute(lateral_error=0.6, curvature=0.0, dt=0.05)
        assert d2 > 0.0

    def test_nan_inputs_center_steering_and_slow_speed_conservatively(self) -> None:
        """Verify non-finite NaN error or curvature fail safely in PID and speed control.

        Description:
            Ensures ``PIDSteeringController`` stays centered (50%) and
            ``AdaptiveSpeedController`` drops to ``min_curve_speed_pct``
            instead of commanding full throttle or hard-right steering.

        Args:
            None.

        Returns:
            None.
        """
        pid = PIDSteeringController()
        wheel, p_term, i_term, d_term, ff_term = pid.compute(
            lateral_error=float("nan"),
            curvature=float("nan"),
            dt=float("nan"),
        )
        assert wheel == pytest.approx(settings.WHEEL_PERCENT_CENTER)
        assert (p_term, i_term, d_term, ff_term) == (0.0, 0.0, 0.0, 0.0)

        profile = TunableProfile(max_straight_speed_pct=80.0, min_curve_speed_pct=30.0)
        spd = AdaptiveSpeedController(profile)
        safe_speed = spd.compute(
            lateral_error=float("nan"),
            curvature=float("nan"),
            lane_detected=True,
        )
        assert safe_speed == pytest.approx(30.0)


class TestAdaptiveSpeedController:
    """Verifies adaptive straightaway acceleration and curve deceleration.

    Description:
        Confirms speed stays in [0, 100]% (no reverse), slows cleanly into
        hairpins, and reduces speed during low-confidence turn memory.
    """

    def test_fast_on_straights_and_slower_in_sharp_curves(self) -> None:
        """Verify straightaway targets max speed while sharp curve decelerates to min.

        Description:
            Compares straight, medium turn, and sharp hairpin speeds.

        Args:
            None.

        Returns:
            None.
        """
        profile = TunableProfile(max_straight_speed_pct=82.0, min_curve_speed_pct=32.0)
        ctrl = AdaptiveSpeedController(profile)

        straight = ctrl.compute(lateral_error=0.0, curvature=0.0, lane_detected=True)
        medium = ctrl.compute(lateral_error=0.35, curvature=0.4, lane_detected=True)
        hairpin = ctrl.compute(lateral_error=1.0, curvature=1.0, lane_detected=True)

        assert straight == pytest.approx(82.0)
        assert hairpin == pytest.approx(32.0)
        assert hairpin < medium < straight

    def test_turn_memory_reduces_speed_and_lost_lane_stops(self) -> None:
        """Verify blind turn memory applies safety factor and total lane loss stops.

        Description:
            Checks safe graceful degradation when vision temporarily loses lock.

        Args:
            None.

        Returns:
            None.
        """
        ctrl = AdaptiveSpeedController(TunableProfile(max_straight_speed_pct=80.0, min_curve_speed_pct=40.0))
        locked = ctrl.compute(0.2, 0.2, lane_detected=True, using_turn_memory=False)
        memory = ctrl.compute(0.2, 0.2, lane_detected=False, using_turn_memory=True)
        lost = ctrl.compute(0.2, 0.2, lane_detected=False, using_turn_memory=False)

        assert memory == pytest.approx(locked * settings.LOW_CONFIDENCE_SPEED_FACTOR)
        assert lost == pytest.approx(settings.LOST_LANE_SPEED_PCT)
        assert 0.0 <= lost <= 100.0

    def test_target_cruise_speed_and_slope_rate_scale_speed_cleanly(self) -> None:
        """Verify Target Cruise Speed scales straight/turn pace and slope_rate slows entry.

        Description:
            Compares low, medium, and high ``target_cruise_speed_pct`` settings
            and confirms rapid curve-entry ``slope_rate`` proactively reduces speed.

        Args:
            None.

        Returns:
            None.
        """
        low = AdaptiveSpeedController(
            TunableProfile(target_cruise_speed_pct=45.0, max_straight_speed_pct=95.0, min_curve_speed_pct=25.0)
        )
        mid = AdaptiveSpeedController(
            TunableProfile(target_cruise_speed_pct=65.0, max_straight_speed_pct=95.0, min_curve_speed_pct=25.0)
        )
        high = AdaptiveSpeedController(
            TunableProfile(target_cruise_speed_pct=90.0, max_straight_speed_pct=95.0, min_curve_speed_pct=25.0)
        )

        s_low = low.compute(0.0, 0.0)
        s_mid = mid.compute(0.0, 0.0)
        s_high = high.compute(0.0, 0.0)
        assert s_low < s_mid < s_high

        steady_turn = high.compute(0.15, 0.25, slope_rate=0.0)
        sudden_entry = high.compute(0.15, 0.25, slope_rate=2.5)
        assert sudden_entry < steady_turn


class TestDrivingStateMachine:
    """Verifies steering slew limiting, oscillation stabilization, and bounded recovery.

    Description:
        Tests every safety invariant of ``DrivingStateMachine`` deterministically.
    """

    def test_steering_slew_rate_limiter_caps_single_step_delta(self) -> None:
        """Verify instantaneous steering jump is capped by STEERING_MAX_SLEW_PER_STEP_PCT.

        Description:
            Commands full right (100%) from neutral center (50%) and verifies
            the emitted wheel angle changes by no more than the slew cap.

        Args:
            None.

        Returns:
            None.
        """
        fsm = DrivingStateMachine(auto_recovery_enabled=True)
        out = fsm.step(
            raw_wheel_pct=100.0,
            raw_speed_pct=70.0,
            lateral_error=0.3,
            lane_detected=True,
            using_turn_memory=False,
        )
        assert out.drive_state == settings.DRIVE_STATE_NORMAL
        assert out.wheel_pct == pytest.approx(
            settings.WHEEL_PERCENT_CENTER + settings.STEERING_MAX_SLEW_PER_STEP_PCT
        )

    def test_oscillation_triggers_stabilize_and_resumes_after_steady_frames(self) -> None:
        """Verify rapid left-right wobble enters STABILIZE crawl and exits smoothly.

        Description:
            Feeds alternating left/right steering commands to trigger the
            oscillation detector, asserts speed drops to ``<= STABILIZE_SPEED_PCT``,
            and confirms steady centered frames return cleanly to ``NORMAL_DRIVE``.

        Args:
            None.

        Returns:
            None.
        """
        fsm = DrivingStateMachine(auto_recovery_enabled=True)
        osc_seq = [62.0, 38.0, 64.0, 36.0, 62.0, 38.0]
        last_out = None
        for target_w in osc_seq:
            last_out = fsm.step(
                raw_wheel_pct=target_w,
                raw_speed_pct=80.0,
                lateral_error=0.2,
                lane_detected=True,
                using_turn_memory=False,
            )
        assert last_out is not None
        assert last_out.drive_state == settings.DRIVE_STATE_STABILIZE
        assert last_out.speed_pct <= settings.STABILIZE_SPEED_PCT

        # Hold calm centered tracking until STABILIZE exits cleanly
        for _ in range(settings.STABILIZE_STEADY_FRAMES_REQUIRED + 12):
            last_out = fsm.step(
                raw_wheel_pct=50.0,
                raw_speed_pct=80.0,
                lateral_error=0.05,
                lane_detected=True,
                using_turn_memory=False,
            )
        assert last_out.drive_state == settings.DRIVE_STATE_NORMAL

    def test_recovery_reverse_counter_steers_and_respects_retry_limit(self) -> None:
        """Verify sustained off-track triggers bounded reverse and halts after max retries.

        Description:
            Simulates persistent off-track excursion to the right (``off_track_side > 0``),
            verifies ``RECOVERY_REVERSE`` commands negative throttle and right
            counter-steer (>50%), and confirms the retry ceiling prevents
            infinite reversing.

        Args:
            None.

        Returns:
            None.
        """
        fsm = DrivingStateMachine(auto_recovery_enabled=True)
        saw_reverse = False
        reverse_steps = 0
        last_out = None

        for _ in range(400):
            last_out = fsm.step(
                raw_wheel_pct=50.0,
                raw_speed_pct=0.0,
                lateral_error=0.0,
                lane_detected=False,
                using_turn_memory=False,
                is_off_track=True,
                off_track_side=0.8,
            )
            if last_out.drive_state == settings.DRIVE_STATE_RECOVERY_REVERSE:
                saw_reverse = True
                reverse_steps += 1
                assert last_out.allow_reverse is True
                assert last_out.speed_pct < 0.0
                assert last_out.wheel_pct > settings.WHEEL_PERCENT_CENTER

        assert saw_reverse is True
        # Bounded retries must stop reversing eventually and hold neutral stop
        assert reverse_steps <= settings.RECOVERY_MAX_REVERSE_FRAMES * settings.RECOVERY_MAX_RETRIES + 5
        assert last_out is not None
        assert last_out.allow_reverse is False
        assert last_out.speed_pct == pytest.approx(settings.LOST_LANE_SPEED_PCT)


class TestAutopilotController:
    """Verifies mode arbitration, manual WASD driving, and Emergency Stop latch.

    Description:
        Tests integration between ``VisionResult``, ``AutopilotController``,
        and ``CarInterface`` actuation.
    """

    def test_autonomous_mode_steers_correctly_from_vision_result(
        self,
        frame_factory,
    ) -> None:
        """Verify AUTONOMOUS mode turns right on a right-curving frame with valid speed.

        Description:
            Feeds a synthetic right-curving white-mat frame through the vision
            pipeline into ``AutopilotController`` and asserts right steering
            (>50%) and positive non-reverse speed.

        Args:
            frame_factory: Pytest synthetic FPV frame generator fixture.

        Returns:
            None.
        """
        pipeline = ColorAgnosticVisionPipeline()
        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        frame = frame_factory(road_luma=215, line_luma=20, curve_shift_px=140.0)
        vision = pipeline.process(frame)

        cmd = autopilot.compute_command(vision=vision, dt=0.033)
        assert cmd.mode == settings.MODE_AUTONOMOUS
        assert cmd.emergency_stop is False
        assert cmd.allow_reverse is False
        assert 50.0 < cmd.wheel_pct <= 100.0
        assert 0.0 < cmd.speed_pct <= 100.0

    def test_manual_mode_keyboard_controls(self) -> None:
        """Verify WASD/Arrow manual inputs map cleanly to left/right/forward/reverse.

        Description:
            Exercises forward-left, backward-right (with reverse enabled), and
            neutral idle keyboard states.

        Args:
            None.

        Returns:
            None.
        """
        autopilot = AutopilotController(initial_mode=settings.MODE_MANUAL)

        cmd_fl = autopilot.compute_command(
            vision=None,
            dt=0.033,
            manual_input=ManualInputState(forward=True, left=True),
        )
        assert cmd_fl.mode == settings.MODE_MANUAL
        assert cmd_fl.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MIN)
        assert cmd_fl.speed_pct == pytest.approx(settings.MANUAL_DRIVE_SPEED_PCT)
        assert cmd_fl.allow_reverse is False

        cmd_br = autopilot.compute_command(
            vision=None,
            dt=0.033,
            manual_input=ManualInputState(backward=True, right=True),
        )
        assert cmd_br.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MAX)
        assert cmd_br.speed_pct == pytest.approx(settings.MANUAL_REVERSE_SPEED_PCT)
        assert cmd_br.allow_reverse is True

        cmd_idle = autopilot.compute_command(vision=None, dt=0.033, manual_input=ManualInputState())
        assert cmd_idle.wheel_pct == pytest.approx(50.0)
        assert cmd_idle.speed_pct == pytest.approx(0.0)

    def test_emergency_stop_latches_and_dispatches_to_car_interface(self) -> None:
        """Verify Emergency Stop latches STOPPED and calls car.emergency_stop().

        Description:
            Triggers emergency stop, verifies subsequent ticks remain stopped
            even with forward manual keys held, confirms ``apply_to_car`` calls
            ``car.emergency_stop()``, and checks safe resume into MANUAL mode.

        Args:
            None.

        Returns:
            None.
        """
        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        car = StubCar()

        autopilot.trigger_emergency_stop()
        assert autopilot.is_emergency_stopped is True
        assert autopilot.mode == settings.MODE_STOPPED

        cmd = autopilot.compute_command(
            vision=None,
            dt=0.033,
            manual_input=ManualInputState(forward=True, right=True),
        )
        assert cmd.emergency_stop is True
        assert cmd.wheel_pct == pytest.approx(50.0)
        assert cmd.speed_pct == pytest.approx(0.0)

        autopilot.apply_to_car(car, cmd)
        assert car.emergency_stops == 1
        assert car.get_last_command() == (50.0, 0.0)

        # Toggling from STOPPED resumes safely in MANUAL first
        resumed = autopilot.toggle_auto_manual()
        assert resumed == settings.MODE_MANUAL
        assert autopilot.is_emergency_stopped is False

    def test_invalid_mode_raises_value_error(self) -> None:
        """Verify setting an unrecognized mode raises ValueError.

        Description:
            Guards against typoed mode strings in UI or CLI code.

        Args:
            None.

        Returns:
            None.
        """
        autopilot = AutopilotController()
        with pytest.raises(ValueError, match="Unsupported mode"):
            autopilot.set_mode("HYPERDRIVE")


class TestHybridStanleyPurePursuitAndRacingSpeed:
    """Verifies Hybrid Stanley + Pure Pursuit steering, Slow-In/Fast-Out, and fast reverse.

    Description:
        Validates DARPA/F1TENTH hybrid lateral steering lock authority,
        3-phase corner speed profiling (STRAIGHT -> BRAKE_ENTRY -> APEX_ACCEL),
        adaptive corner slew-rate unlocking, and upgraded reverse speed across
        manual mode, autonomous recovery, and UDP hardware encoding.
    """

    def test_hybrid_controller_reaches_full_steering_lock_on_sharp_turns(self) -> None:
        """Verify Hybrid Stanley + Pure Pursuit centers cleanly and reaches full lock on hairpins.

        Description:
            Confirms zero heading/CTE outputs exact 50.0%, speed-adaptive Pure
            Pursuit lookahead ``L_d(v)`` grows with velocity, and tight left/right
            hairpins command full steering authority (<=5% left, >=95% right)
            to eliminate understeering.

        Args:
            None.

        Returns:
            None.
        """
        ctrl = HybridStanleyPurePursuitController()

        # Straight centered equilibrium
        neutral = ctrl.compute(
            near_slope=0.0,
            far_slope=0.0,
            curvature_delta=0.0,
            cross_track_error_m=0.0,
            speed_mps=1.5,
            ground_points=[(0.6, 0.0), (1.0, 0.0), (1.5, 0.0)],
        )
        assert neutral.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_CENTER)
        assert neutral.stanley_rad == pytest.approx(0.0)
        assert neutral.pure_pursuit_rad == pytest.approx(0.0)

        # Speed-adaptive lookahead grows cleanly with velocity
        slow_out = ctrl.compute(0.1, 0.2, 0.1, 0.05, speed_mps=0.4, ground_points=[(0.5, 0.05), (1.4, 0.20)])
        fast_out = ctrl.compute(0.1, 0.2, 0.1, 0.05, speed_mps=2.2, ground_points=[(0.5, 0.05), (1.4, 0.20)])
        assert fast_out.lookahead_dist_m > slow_out.lookahead_dist_m

        # Sharp right hairpin reaches full steering lock (>=95%)
        sharp_right = ctrl.compute(
            near_slope=0.75,
            far_slope=1.15,
            curvature_delta=0.40,
            cross_track_error_m=0.35,
            speed_mps=1.1,
            ground_points=[(0.55, 0.35), (0.85, 0.70), (1.10, 1.15)],
        )
        assert sharp_right.wheel_pct >= 95.0

        # Sharp left hairpin reaches full left lock (<=5%)
        sharp_left = ctrl.compute(
            near_slope=-0.75,
            far_slope=-1.15,
            curvature_delta=-0.40,
            cross_track_error_m=-0.35,
            speed_mps=1.1,
            ground_points=[(0.55, -0.35), (0.85, -0.70), (1.10, -1.15)],
        )
        assert sharp_left.wheel_pct <= 5.0

    def test_slow_in_fast_out_phases_and_master_speed_scaling(self) -> None:
        """Verify STRAIGHT -> BRAKE_ENTRY -> APEX_ACCEL transitions and Master Speed scaling.

        Description:
            Confirms proactive pre-turn braking slows speed BEFORE corner entry
            when ``far_slope`` / ``curvature_delta`` spikes, apex straightening
            switches to ``APEX_ACCEL`` accelerating cleanly back up, and all 4
            Master Drive Speed presets scale all phases proportionally.

        Args:
            None.

        Returns:
            None.
        """
        ctrl = AdaptiveSpeedController()

        # 1. Straightaway cruise
        spd_straight, ph_straight = ctrl.compute_with_phase(
            lateral_error=0.04,
            curvature=0.05,
            lane_detected=True,
            near_slope=0.04,
            far_slope=0.05,
            curvature_delta=0.01,
        )
        assert ph_straight == settings.CORNER_PHASE_STRAIGHT

        # 2. Pre-turn braking (far_slope spikes while car is still straight!)
        spd_brake, ph_brake = ctrl.compute_with_phase(
            lateral_error=0.08,
            curvature=0.75,
            lane_detected=True,
            near_slope=0.12,
            far_slope=0.95,
            curvature_delta=0.83,
        )
        assert ph_brake == settings.CORNER_PHASE_BRAKE_ENTRY
        assert spd_brake < spd_straight

        # 3. Apex acceleration (lookahead straightening out + safe CTE -> power out!)
        spd_apex, ph_apex = ctrl.compute_with_phase(
            lateral_error=0.12,
            curvature=0.25,
            lane_detected=True,
            near_slope=0.72,
            far_slope=0.18,
            curvature_delta=-0.54,
        )
        assert ph_apex == settings.CORNER_PHASE_APEX_ACCEL
        assert spd_brake < spd_apex <= spd_straight

        # 4. Master Speed presets monotonically scale straight, brake, and apex speeds
        prev_straight = 0.0
        for _label, preset_pct in settings.MASTER_SPEED_PRESETS:
            c, ms, mc = compute_master_scaled_speeds(preset_pct)
            preset_ctrl = AdaptiveSpeedController(
                TunableProfile(
                    target_cruise_speed_pct=c,
                    max_straight_speed_pct=ms,
                    min_curve_speed_pct=mc,
                )
            )
            p_straight, _ = preset_ctrl.compute_with_phase(0.0, 0.0, True, near_slope=0.02, far_slope=0.02)
            assert p_straight > prev_straight
            prev_straight = p_straight

    def test_adaptive_corner_slew_and_upgraded_fast_reverse_speed(self) -> None:
        """Verify sharp turns unlock full steering slew and reverse speed is brisk.

        Description:
            Confirms ``DrivingStateMachine`` allows immediate high-authority
            steering changes during sharp corners (preventing understeer), and
            verifies upgraded brisk reverse constants across Manual mode,
            Autonomous ``RECOVERY_REVERSE``, simulator kinematics, and UDP
            reverse throttle mapping.

        Args:
            None.

        Returns:
            None.
        """
        fsm = DrivingStateMachine(auto_recovery_enabled=True)
        # Sharp corner (large far_slope) unlocks full corner slew rate
        out = fsm.step(
            raw_wheel_pct=100.0,
            raw_speed_pct=45.0,
            lateral_error=0.55,
            lane_detected=True,
            using_turn_memory=False,
            near_slope=0.40,
            far_slope=0.90,
            curvature=0.80,
        )
        assert out.wheel_pct >= settings.WHEEL_PERCENT_CENTER + settings.STEERING_CORNER_SLEW_PER_STEP_PCT - 0.1

        # Upgraded fast reverse constants & hardware deadband overcome
        assert settings.MANUAL_REVERSE_SPEED_PCT <= -70.0
        assert settings.RECOVERY_REVERSE_SPEED_PCT <= -65.0
        assert settings.SIM_CAR_MAX_REVERSE_MPS >= 1.8
        rev_low = UDPProtocol.speed_pct_to_byte(-10.0, allow_reverse=True)
        rev_full = UDPProtocol.speed_pct_to_byte(-100.0, allow_reverse=True)
        assert rev_full == settings.THROTTLE_BYTE_MAX_REV
        assert rev_full < rev_low <= settings.THROTTLE_BYTE_MIN_REV < settings.THROTTLE_BYTE_STOP

    def test_near_slope_dominance_anti_drift_deadband_and_slope_signs(self) -> None:
        """Verify dead-straight deadband, near-slope dominance, and strict steering signs.

        Description:
            Confirms:
              1. Tiny straight-line jitter (|lat| < 0.03, |slope| < 3 deg) yields
                 exact 50.0% steering (zero frame-1 left drift).
              2. Straight near dashes + sharp far curve keeps steering calm near
                 straight while slowing speed proactively (BRAKE_ENTRY).
              3. Positive near slope (up-and-right) steers >50% and negative
                 near slope (up-and-left) steers <50%.

        Args:
            None.

        Returns:
            None.
        """
        ctrl = HybridStanleyPurePursuitController()
        spd = AdaptiveSpeedController()

        # 1. Anti-drift deadband -> exact 50.0% on tiny straight-line noise
        dead = ctrl.compute(
            near_slope=-0.02,
            far_slope=-0.02,
            curvature_delta=0.0,
            cross_track_error_m=-0.008,
            speed_mps=1.2,
            lateral_error=-0.02,
        )
        assert dead.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_CENTER)

        # 2. Straight near dashes + sharp far curve: calm steering, proactive braking
        near_straight_far_curve = ctrl.compute(
            near_slope=0.0,
            far_slope=0.85,
            curvature_delta=0.85,
            cross_track_error_m=0.0,
            speed_mps=1.6,
            lateral_error=0.0,
        )
        assert abs(near_straight_far_curve.wheel_pct - 50.0) < 6.0
        spd_val, phase = spd.compute_with_phase(
            lateral_error=0.0,
            curvature=0.75,
            lane_detected=True,
            near_slope=0.0,
            far_slope=0.85,
            curvature_delta=0.85,
        )
        assert phase == settings.CORNER_PHASE_BRAKE_ENTRY
        assert spd_val < settings.DEFAULT_MAX_STRAIGHT_SPEED_PCT

        # 3. Strict slope sign invariants
        right_out = ctrl.compute(0.45, 0.45, 0.0, 0.0, speed_mps=1.0, lateral_error=0.0)
        left_out = ctrl.compute(-0.45, -0.45, 0.0, 0.0, speed_mps=1.0, lateral_error=0.0)
        assert right_out.wheel_pct > 50.0
        assert left_out.wheel_pct < 50.0

    def test_hard_turn_commitment_holds_lock_and_never_flips_on_dash_loss(self) -> None:
        """Verify losing dashes mid-90-deg right turn holds strong right lock without flipping.

        Description:
            Feeds a sharp right corner (3 chained dashes angling right) to latch
            ``committed_turn_dir == +1``, then feeds 10 consecutive blank frames
            (0 dashes visible, mimicking dashes exiting the right frame edge),
            asserting ``wheel_pct > 80%`` throughout and never flipping left.
            Then feeds aligned straight dashes and confirms commitment clears.

        Args:
            None.

        Returns:
            None.
        """
        import numpy as np

        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        dummy_mask = np.zeros((10, 10, 3), dtype=np.uint8)

        sharp_right_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.95,
                center_points=[(380, 440), (470, 380), (560, 320)],
                dashed_points=[(380, 440), (470, 380), (560, 320)],
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((380, 440), (470, 380), 1.5, 56.3)],
                near_slope=0.85,
                far_slope=0.90,
                curvature=0.85,
                lateral_error=0.35,
                target_point=(470, 380),
                curvature_delta=0.05,
                cross_track_error_m=0.22,
            ),
            debug_mask=dummy_mask,
            processing_ms=5.0,
        )
        cmd_enter = autopilot.compute_command(sharp_right_vision, dt=0.033)
        assert autopilot.committed_turn_dir == 1
        assert cmd_enter.wheel_pct > 65.0

        # Dashes exit right edge of frame (0 dashes visible) -> MUST hold right lock (>80%), NEVER flip left!
        lost_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=False,
                using_turn_memory=False,
                confidence=0.0,
                center_points=[],
                dashed_points=[],
            ),
            slope=SlopeAnalysis(
                segments=[],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=(320, 372),
            ),
            debug_mask=dummy_mask,
            processing_ms=5.0,
        )
        for _ in range(10):
            cmd_hold = autopilot.compute_command(lost_vision, dt=0.033)
            assert cmd_hold.wheel_pct > 80.0
            assert cmd_hold.speed_pct > 0.0

        # Re-aligned straight multi-dash frames clear commitment cleanly
        aligned_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.95,
                center_points=[(320, 440), (320, 380), (320, 320)],
                dashed_points=[(320, 440), (320, 380), (320, 320)],
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((320, 440), (320, 380), 0.0, 0.0)],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=(320, 380),
            ),
            debug_mask=dummy_mask,
            processing_ms=5.0,
        )
        for _ in range(6):
            autopilot.compute_command(aligned_vision, dt=0.033)
        assert autopilot.committed_turn_dir == 0

    def test_preview_speed_hysteresis_asymmetric_slew_anti_stall_and_confidence_governor(
        self,
    ) -> None:
        """Verify fast slowdown, cautious straight hysteresis, asymmetric slew, anti-stall, and brief-gap crawl.

        input: none
        output: None
        """
        profile = TunableProfile(
            target_cruise_speed_pct=85.0,
            max_straight_speed_pct=95.0,
            min_curve_speed_pct=42.0,
        )
        ctrl = AdaptiveSpeedController(profile=profile)

        # 1. Establish straight high speed
        spd_straight, _, state0 = ctrl.compute_preview_speed(
            near_error=0.0,
            far_error=0.0,
            bend_metric=0.0,
            steering_ratio=0.0,
            confidence=0.95,
            dt=0.05,
            lane_detected=True,
        )
        assert state0 == settings.SPEED_STATE_STRAIGHT
        assert spd_straight >= 85.0

        # 2. Immediate 1-frame drop to APPROACHING_TURN when far bend spikes (rapid deceleration)
        spd_approach, _, state_app = ctrl.compute_preview_speed(
            near_error=0.02,
            far_error=0.55,
            bend_metric=0.65,
            steering_ratio=0.10,
            confidence=0.92,
            dt=0.05,
            far_slope=0.80,
            curvature_delta=0.80,
            lane_detected=True,
        )
        assert state_app == settings.SPEED_STATE_APPROACHING_TURN
        decel_drop = spd_straight - spd_approach
        assert decel_drop > 5.0

        # 3. Cautious hysteresis: 1 straight frame does NOT immediately snap back to STRAIGHT
        spd_accel1, _, state_hyst = ctrl.compute_preview_speed(
            near_error=0.0,
            far_error=0.0,
            bend_metric=0.0,
            steering_ratio=0.0,
            confidence=0.95,
            dt=0.05,
            lane_detected=True,
        )
        assert state_hyst != settings.SPEED_STATE_STRAIGHT
        # Asymmetric slew: acceleration rise over equal dt is strictly smaller than rapid deceleration
        assert (spd_accel1 - spd_approach) < decel_drop

        # After configured consecutive calm straight frames -> promotes cleanly to STRAIGHT
        for _ in range(settings.SPEED_STRAIGHT_HYSTERESIS_FRAMES):
            _, _, state_promoted = ctrl.compute_preview_speed(
                near_error=0.0,
                far_error=0.0,
                bend_metric=0.0,
                steering_ratio=0.0,
                confidence=0.95,
                dt=0.05,
                lane_detected=True,
            )
        assert state_promoted == settings.SPEED_STATE_STRAIGHT

        # 4. High-steering-lock anti-stall floor keeps cornering throttle above stall at full lock
        ctrl_turn = AdaptiveSpeedController(profile=profile)
        spd_lock, _, state_turn = ctrl_turn.compute_preview_speed(
            near_error=0.60,
            far_error=0.60,
            bend_metric=0.80,
            steering_ratio=0.95,
            confidence=0.40,
            dt=0.05,
            near_slope=0.70,
            lane_detected=True,
        )
        assert state_turn == settings.SPEED_STATE_TURNING
        assert spd_lock >= profile.min_curve_speed_pct * settings.ANTI_STALL_FLOOR_RATIO * 0.85

        # 5. Brief gap crawl holds low forward crawl, then stops cleanly past brief-loss window
        ctrl_gap = AdaptiveSpeedController(profile=profile)
        spd_brief, _, _ = ctrl_gap.compute_preview_speed(
            near_error=0.0,
            far_error=0.0,
            bend_metric=0.0,
            steering_ratio=0.0,
            confidence=0.50,
            dt=0.05,
            lane_detected=False,
            using_turn_memory=False,
            missed_time_sec=0.08,
        )
        assert spd_brief > 0.0
        spd_lost, _, state_rec = ctrl_gap.compute_preview_speed(
            near_error=0.0,
            far_error=0.0,
            bend_metric=0.0,
            steering_ratio=0.0,
            confidence=0.10,
            dt=0.05,
            lane_detected=False,
            using_turn_memory=False,
            missed_time_sec=0.50,
        )
        assert state_rec == settings.SPEED_STATE_RECOVERY
        assert spd_lost == settings.LOST_LANE_SPEED_PCT

    def test_preview_steering_speed_adaptive_far_feedforward_and_derivative_reset(self) -> None:
        """Verify speed-adaptive far-preview feedforward and zero derivative kick after reset.

        input: none
        output: None
        """
        hybrid = HybridStanleyPurePursuitController(profile=TunableProfile())
        low_spd = hybrid.compute(
            near_slope=0.12,
            far_slope=0.45,
            curvature_delta=0.33,
            cross_track_error_m=0.04,
            speed_mps=0.2,
            lateral_error=0.05,
            far_lateral_error=0.65,
        )
        high_spd = hybrid.compute(
            near_slope=0.12,
            far_slope=0.45,
            curvature_delta=0.33,
            cross_track_error_m=0.04,
            speed_mps=2.2,
            lateral_error=0.05,
            far_lateral_error=0.65,
        )
        assert high_spd.wheel_pct > low_spd.wheel_pct

        # Derivative reset eliminates derivative kick after dropout/recovery exit
        pid = PIDSteeringController(profile=TunableProfile())
        pid.compute(lateral_error=-0.4, curvature=0.0, dt=0.033)
        pid.reset_derivative()
        _, _, _, d_term_after_reset, _ = pid.compute(lateral_error=0.6, curvature=0.0, dt=0.033)
        assert d_term_after_reset == pytest.approx(0.0)

    def test_turn_memory_planner_buffers_approaching_right_turn_and_executes_when_dashes_vanish(
        self,
    ) -> None:
        """Verify TurnMemoryPlanner queues an upcoming right turn and executes lock when dashes disappear.

        input: none
        output: None
        """
        from src.control import TurnMemoryPlanner

        planner = TurnMemoryPlanner()
        # 1. Feed approaching right-turn dashes for confirm frames -> buffers RIGHT turn
        for _ in range(settings.TURN_MEMORY_CONFIRM_FRAMES + 1):
            dec = planner.update(
                detected=True,
                num_dashes=4,
                near_slope=0.10,
                far_slope=0.68,
                bend_metric=0.58,
                lateral_error=0.05,
                confidence=0.92,
                speed_mps=1.5,
                dt=0.033,
            )
        assert planner.upcoming_turn is not None
        assert planner.upcoming_turn.direction == 1
        assert planner.upcoming_turn.direction_label == "RIGHT"
        assert dec.executing is False

        # 2. Dashes exit frame mid-turn (0 dashes detected) -> executes strong RIGHT lock, never flips left
        for _ in range(10):
            dec_exec = planner.update(
                detected=False,
                num_dashes=0,
                near_slope=0.0,
                far_slope=0.0,
                bend_metric=0.0,
                lateral_error=0.0,
                confidence=0.1,
                speed_mps=1.0,
                dt=0.033,
            )
            assert dec_exec.executing is True
            assert dec_exec.wheel_override_pct is not None
            assert dec_exec.wheel_override_pct >= 88.0

        # 3. Exit straight dashes (>=2 aligned) clear buffered turn cleanly
        for _ in range(settings.TURN_MEMORY_EXIT_STREAK + 1):
            dec_clear = planner.update(
                detected=True,
                num_dashes=3,
                near_slope=0.02,
                far_slope=0.03,
                bend_metric=0.02,
                lateral_error=0.03,
                confidence=0.95,
                speed_mps=1.4,
                dt=0.033,
            )
        assert dec_clear.executing is False
        assert planner.upcoming_turn is None

    def test_latency_compensator_projects_forward_pose_and_transforms_ground_points(
        self,
    ) -> None:
        """Verify LatencyCompensator predicts forward bicycle pose and transforms ground points cleanly.

        input: none
        output: None
        """
        from src.control import LatencyCompensator

        # 0 ms latency is exact identity pass-through
        comp_zero = LatencyCompensator(latency_ms=0.0)
        pts = [(1.2, 0.1), (2.0, 0.25)]
        out_zero, pose_zero = comp_zero.compensate_ground_points(pts, fallback_wheel_pct=80.0, fallback_speed_mps=1.5)
        assert out_zero == pts
        assert pose_zero.x_fwd_m == 0.0 and pose_zero.yaw_rad == 0.0

        # 150 ms latency while steering right predicts positive forward travel & rightward yaw
        comp = LatencyCompensator(latency_ms=150.0)
        for _ in range(6):
            comp.record_command(wheel_pct=85.0, speed_pct=70.0, dt=0.033)
        out_pts, pose = comp.compensate_ground_points(pts)
        assert pose.x_fwd_m > 0.15
        assert pose.yaw_rad > 0.10
        # Ground points move closer in forward distance z_comp < z_orig
        assert out_pts[0][0] < pts[0][0]
        assert out_pts[1][0] < pts[1][0]

    def test_short_reverse_reacquire_backs_up_on_lost_dashes_and_exits_on_two_dashes(
        self,
    ) -> None:
        """Verify SHORT_REVERSE_REACQUIRE triggers on sustained 0 dashes and exits immediately on 2 dashes.

        input: none
        output: None
        """
        fsm = DrivingStateMachine(auto_recovery_enabled=True)
        # Establish last known road side on the right before losing all dashes
        fsm.step(
            raw_wheel_pct=65.0,
            raw_speed_pct=60.0,
            lateral_error=0.25,
            lane_detected=True,
            using_turn_memory=False,
            num_dashes=3,
        )
        # Sustained 0 dashes -> triggers SHORT_REVERSE_REACQUIRE
        out = None
        for _ in range(settings.LOST_LANE_TRIGGER_FRAMES + settings.SHORT_REVERSE_PAUSE_FRAMES + 2):
            out = fsm.step(
                raw_wheel_pct=50.0,
                raw_speed_pct=0.0,
                lateral_error=0.0,
                lane_detected=False,
                using_turn_memory=False,
                is_off_track=False,
                num_dashes=0,
            )
        assert out is not None
        assert out.drive_state == settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE
        assert out.allow_reverse is True
        assert out.speed_pct < 0.0

        # The instant >= 2 valid dashes reappear in forward corridor -> immediate exit to NORMAL_DRIVE
        out_exit = fsm.step(
            raw_wheel_pct=52.0,
            raw_speed_pct=60.0,
            lateral_error=0.10,
            lane_detected=True,
            using_turn_memory=False,
            is_off_track=False,
            num_dashes=2,
        )
        assert out_exit.drive_state == settings.DRIVE_STATE_NORMAL
        assert out_exit.allow_reverse is False
        assert out_exit.speed_pct > 0.0

    @pytest.mark.parametrize("turn_dir", [-1, 1], ids=["sharp_left_90", "sharp_right_90"])
    def test_sharp_90_turn_queues_and_holds_true_full_lock_on_dash_dropout(
        self,
        turn_dir: int,
    ) -> None:
        """Verify 90-degree turn queues in TurnMemoryPlanner and commands TRUE 0%/100% full lock.

        input: turn_dir (int -1 for left, +1 for right)
        output: None
        """
        import numpy as np

        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        dummy_mask = np.zeros((10, 10, 3), dtype=np.uint8)
        tip_x = 580 if turn_dir > 0 else 60
        mid_x = 460 if turn_dir > 0 else 180
        near_x = 360 if turn_dir > 0 else 280

        approach_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.92,
                center_points=[(near_x, 440), (mid_x, 380), (tip_x, 330)],
                dashed_points=[(near_x, 440), (mid_x, 380), (tip_x, 330)],
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((near_x, 440), (mid_x, 380), 1.5 * turn_dir, 56.0 * turn_dir)],
                near_slope=0.30 * turn_dir,
                far_slope=0.88 * turn_dir,
                curvature=0.75 * turn_dir,
                lateral_error=0.12 * turn_dir,
                target_point=(mid_x, 380),
                bend_metric=0.65,
                curvature_delta=0.58 * turn_dir,
                cross_track_error_m=0.08 * turn_dir,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
        )
        for _ in range(settings.TURN_MEMORY_CONFIRM_FRAMES + 1):
            autopilot.compute_command(approach_vision, dt=0.033)
        assert autopilot.upcoming_turn is not None
        assert autopilot.upcoming_turn.direction == turn_dir

        # Dashes leave narrow camera FOV mid-90-deg turn -> instant TRUE 0% or 100% full lock held!
        lost_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=False,
                using_turn_memory=False,
                confidence=0.0,
                center_points=[],
                dashed_points=[],
            ),
            slope=SlopeAnalysis(
                segments=[],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=(320, 372),
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
        )
        for _ in range(8):
            cmd = autopilot.compute_command(lost_vision, dt=0.033)
            assert cmd.turn_memory_active is True
            if turn_dir < 0:
                assert cmd.wheel_pct <= 5.0
            else:
                assert cmd.wheel_pct >= 95.0

    def test_noisy_straight_dashes_stay_locked_within_47_to_53_percent(self) -> None:
        """Verify straight-line anti-drift EMA lock keeps noisy straight wheel inside [47%, 53%].

        input: none
        output: None
        """
        import numpy as np

        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        dummy_mask = np.zeros((10, 10, 3), dtype=np.uint8)
        noise_pattern = (-0.025, 0.022, -0.018, 0.028, -0.024, 0.019, -0.015, 0.021, -0.020, 0.017)

        for idx, jitter in enumerate(noise_pattern):
            cx = int(round(320.0 + jitter * 180.0))
            vision = VisionResult(
                frame_width=640,
                frame_height=480,
                roi_y_start=264,
                detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
                polarity_setting=settings.POLARITY_AUTO,
                road_luminance=210.0,
                tracking=LaneTrackingResult(
                    detected=True,
                    using_turn_memory=False,
                    confidence=0.95,
                    center_points=[(cx, 445), (320, 385), (320, 330)],
                    dashed_points=[(cx, 445), (320, 385), (320, 330)],
                ),
                slope=SlopeAnalysis(
                    segments=[LaneSegment((cx, 445), (320, 385), 0.0, 0.0)],
                    near_slope=jitter * 1.1,
                    far_slope=jitter * 0.8,
                    curvature=jitter * 0.5,
                    lateral_error=jitter,
                    target_point=(320, 385),
                    near_lateral_error=jitter,
                    far_lateral_error=jitter * 0.5,
                    bend_metric=abs(jitter),
                    cross_track_error_m=jitter * 0.25,
                ),
                debug_mask=dummy_mask,
                processing_ms=4.0,
            )
            cmd = autopilot.compute_command(vision, dt=0.033)
            assert 47.0 <= cmd.wheel_pct <= 53.0, f"Step {idx}: wheel={cmd.wheel_pct:.2f}% drifted!"

    def test_high_speed_early_braking_and_safe_corner_cap(self) -> None:
        """Verify Turbo 100% triggers earlier turn braking, brake pulse, and safe corner speed cap.

        input: none
        output: None
        """
        cruise, max_s, min_c = compute_master_scaled_speeds(100.0)
        turbo_profile = TunableProfile(
            target_cruise_speed_pct=cruise,
            max_straight_speed_pct=max_s,
            min_curve_speed_pct=min_c,
        )
        normal_cruise, normal_max, normal_min = compute_master_scaled_speeds(45.0)
        normal_profile = TunableProfile(
            target_cruise_speed_pct=normal_cruise,
            max_straight_speed_pct=normal_max,
            min_curve_speed_pct=normal_min,
        )
        spd_turbo = AdaptiveSpeedController(profile=turbo_profile)
        spd_normal = AdaptiveSpeedController(profile=normal_profile)

        # Build high straightaway speed with >=3 dashes
        for _ in range(10):
            s_hi, _, st_hi = spd_turbo.compute_preview_speed(
                near_error=0.0,
                far_error=0.0,
                bend_metric=0.0,
                steering_ratio=0.0,
                confidence=0.95,
                dt=0.05,
                lane_detected=True,
                num_dashes=4,
            )
        assert st_hi == settings.SPEED_STATE_STRAIGHT
        assert s_hi >= 90.0

        # Moderate upcoming bend triggers early APPROACHING_TURN at Turbo speed while staying STRAIGHT at 45%
        _, _, turbo_early_state = spd_turbo.compute_preview_speed(
            near_error=0.02,
            far_error=0.05,
            bend_metric=0.20,
            steering_ratio=0.05,
            confidence=0.95,
            dt=0.05,
            lane_detected=True,
            num_dashes=4,
        )
        _, _, normal_same_state = spd_normal.compute_preview_speed(
            near_error=0.02,
            far_error=0.05,
            bend_metric=0.20,
            steering_ratio=0.05,
            confidence=0.95,
            dt=0.05,
            lane_detected=True,
            num_dashes=4,
        )
        assert turbo_early_state == settings.SPEED_STATE_APPROACHING_TURN
        assert normal_same_state == settings.SPEED_STATE_STRAIGHT

        # Turn Queue trigger from high speed engages immediate brake pulse + safe corner cap
        s_pulse, _, _ = spd_turbo.compute_preview_speed(
            near_error=0.05,
            far_error=0.45,
            bend_metric=0.65,
            steering_ratio=0.25,
            confidence=0.90,
            dt=0.033,
            lane_detected=True,
            num_dashes=3,
            turn_queued=True,
        )
        assert s_pulse <= settings.PRE_TURN_BRAKE_PULSE_SPEED_PCT + 1.0
        for _ in range(settings.PRE_TURN_BRAKE_PULSE_FRAMES + 2):
            s_corner, _, _ = spd_turbo.compute_preview_speed(
                near_error=0.15,
                far_error=0.45,
                bend_metric=0.65,
                steering_ratio=0.75,
                confidence=0.90,
                dt=0.033,
                near_slope=0.55,
                lane_detected=True,
                num_dashes=2,
                turn_queued=True,
            )
        assert s_corner <= max(turbo_profile.min_curve_speed_pct, settings.MAX_SAFE_CORNER_SPEED_PCT) + 0.5

    @pytest.mark.parametrize("turn_dir", [-1, 1], ids=["left_guardrail_turn", "right_guardrail_turn"])
    def test_boundary_guided_turn_holds_remembered_direction_and_reaches_full_lock(
        self,
        turn_dir: int,
    ) -> None:
        """Verify Tier-2 BOUNDARY_GUIDED_TURN steers decisively away from solid wall up to full lock without flipping.

        input: turn_dir (int -1 for left, +1 for right)
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        dummy_mask = np.zeros((10, 10, 3), dtype=np.uint8)
        tip_x = 580 if turn_dir > 0 else 60
        mid_x = 460 if turn_dir > 0 else 180
        near_x = 360 if turn_dir > 0 else 280

        # 1. Queue upcoming turn while dashes are visible
        approach_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.92,
                center_points=[(near_x, 440), (mid_x, 380), (tip_x, 330)],
                dashed_points=[(near_x, 440), (mid_x, 380), (tip_x, 330)],
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((near_x, 440), (mid_x, 380), 1.4 * turn_dir, 54.0 * turn_dir)],
                near_slope=0.25 * turn_dir,
                far_slope=0.82 * turn_dir,
                curvature=0.70 * turn_dir,
                lateral_error=0.10 * turn_dir,
                target_point=(mid_x, 380),
                bend_metric=0.60,
                curvature_delta=0.57 * turn_dir,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
        )
        for _ in range(settings.TURN_MEMORY_CONFIRM_FRAMES + 1):
            autopilot.compute_command(approach_vision, dt=0.033)

        # 2. Dashes disappear mid-turn, outer solid wall is tight -> Tier 2 commands full lock in remembered dir
        outer_wall_side = settings.BOUNDARY_SIDE_LEFT if turn_dir > 0 else settings.BOUNDARY_SIDE_RIGHT
        wall_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=False,
                using_turn_memory=False,
                confidence=0.0,
                center_points=[],
                dashed_points=[],
            ),
            slope=SlopeAnalysis(
                segments=[],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=(320, 372),
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=outer_wall_side,
                boundary_x_norm=-0.18 * turn_dir,
                boundary_slope=0.45 * turn_dir,
                boundary_margin=0.18,
            ),
        )
        for _ in range(6):
            cmd = autopilot.compute_command(wall_vision, dt=0.033)
            assert cmd.control_tier == settings.CONTROL_TIER_BOUNDARY_TURN
            assert cmd.allow_reverse is False
            if turn_dir < 0:
                assert cmd.wheel_pct <= 5.0
            else:
                assert cmd.wheel_pct >= 95.0

    @pytest.mark.parametrize("reacquire_via", ["solid_border", "dashes"])
    def test_reverse_counter_steer_exits_immediately_on_solid_border_or_dashes(
        self,
        reacquire_via: str,
    ) -> None:
        """Verify Tier-3 REVERSE_COUNTER_STEER reverses briskly on total loss and exits on border OR dashes.

        input: reacquire_via (str 'solid_border' or 'dashes')
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        dummy_mask = np.zeros((10, 10, 3), dtype=np.uint8)

        # 1. Establish initial lane side before losing everything
        seed_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.90,
                center_points=[(390, 440), (390, 380), (390, 330)],
                dashed_points=[(390, 440), (390, 380), (390, 330)],
                last_known_lane_side=1.0,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((390, 440), (390, 380), 0.0, 0.0)],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.25,
                target_point=(390, 380),
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
        )
        autopilot.compute_command(seed_vision, dt=0.033)

        # 2. Complete track loss (neither dashes nor solid border visible) -> triggers Tier 3 reverse
        blind_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=150.0,
            tracking=LaneTrackingResult(detected=False, using_turn_memory=False, confidence=0.0),
            slope=SlopeAnalysis(segments=[], near_slope=0.0, far_slope=0.0, curvature=0.0, lateral_error=0.0, target_point=(320, 372)),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(boundary_visible=False),
        )
        rev_cmd = None
        for _ in range(settings.LOST_LANE_TRIGGER_FRAMES + settings.SHORT_REVERSE_PAUSE_FRAMES + 3):
            rev_cmd = autopilot.compute_command(blind_vision, dt=0.033)
        assert rev_cmd is not None
        assert rev_cmd.control_tier == settings.CONTROL_TIER_REVERSE_COUNTER
        assert rev_cmd.allow_reverse is True
        assert rev_cmd.speed_pct < 0.0
        assert rev_cmd.wheel_pct < settings.WHEEL_PERCENT_CENTER

        # 3. Reacquire EITHER solid border OR dashed line -> immediate forward exit
        if reacquire_via == "solid_border":
            exit_vision = VisionResult(
                frame_width=640,
                frame_height=480,
                roi_y_start=264,
                detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
                polarity_setting=settings.POLARITY_AUTO,
                road_luminance=210.0,
                tracking=LaneTrackingResult(detected=False, using_turn_memory=False, confidence=0.0),
                slope=SlopeAnalysis(segments=[], near_slope=0.0, far_slope=0.0, curvature=0.0, lateral_error=0.0, target_point=(320, 372)),
                debug_mask=dummy_mask,
                processing_ms=4.0,
                boundary=RoadBoundaryObservation(
                    boundary_visible=True,
                    boundary_side=settings.BOUNDARY_SIDE_LEFT,
                    boundary_x_norm=-0.40,
                    boundary_slope=0.10,
                    boundary_margin=0.40,
                ),
            )
        else:
            exit_vision = seed_vision

        exit_cmd = autopilot.compute_command(exit_vision, dt=0.033)
        assert exit_cmd.allow_reverse is False
        assert exit_cmd.speed_pct > 0.0
        assert exit_cmd.control_tier != settings.CONTROL_TIER_REVERSE_COUNTER

    def test_straight_lock_ignores_single_frame_outlier_spike(self) -> None:
        """Verify an isolated 1-frame lateral spike does not break a stable straight lock.

        input: none
        output: None
        """
        import numpy as np

        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        dummy_mask = np.zeros((10, 10, 3), dtype=np.uint8)
        straight_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.95,
                center_points=[(320, 440), (320, 380), (320, 320)],
                dashed_points=[(320, 440), (320, 380), (320, 320)],
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((320, 440), (320, 380), 0.0, 0.0)],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=(320, 380),
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
        )
        for _ in range(3):
            autopilot.compute_command(straight_vision, dt=0.033)

        # Single isolated noisy frame (lateral jump 0.30, mild slope) -> held calm inside [47%, 53%]
        outlier_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.90,
                center_points=[(415, 440), (410, 380), (405, 320)],
                dashed_points=[(415, 440), (410, 380), (405, 320)],
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((415, 440), (410, 380), 0.0, 0.0)],
                near_slope=0.18,
                far_slope=0.15,
                curvature=0.12,
                lateral_error=0.30,
                target_point=(410, 380),
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
        )
        cmd_outlier = autopilot.compute_command(outlier_vision, dt=0.033)
        assert 47.0 <= cmd_outlier.wheel_pct <= 53.0

    @pytest.mark.parametrize("open_side", ["open_right", "open_left"])
    def test_hairpin_front_wall_follow_commands_full_lock_toward_open_corridor(
        self,
        open_side: str,
    ) -> None:
        """Verify approaching a front-crossing solid wall commands strong/full lock toward the open road.

        input: open_side (str 'open_right' or 'open_left')
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        dummy_mask = np.zeros((10, 10, 3), dtype=np.uint8)
        bias = 0.58 if open_side == "open_right" else -0.58
        wall_side = (
            settings.BOUNDARY_SIDE_LEFT
            if open_side == "open_right"
            else settings.BOUNDARY_SIDE_RIGHT
        )

        hairpin_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=215.0,
            tracking=LaneTrackingResult(
                detected=False,
                using_turn_memory=False,
                confidence=0.0,
                center_points=[],
                dashed_points=[],
                near_dashed_valid=False,
            ),
            slope=SlopeAnalysis(
                segments=[],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=(320, 372),
            ),
            debug_mask=dummy_mask,
            processing_ms=5.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=wall_side,
                boundary_x_norm=0.05 if open_side == "open_left" else -0.05,
                boundary_slope=0.65 if open_side == "open_right" else -0.65,
                boundary_margin=0.22,
                front_wall_distance_norm=0.24,
                open_corridor_bias=bias,
            ),
        )

        cmd = autopilot.compute_command(hairpin_vision, dt=0.033)
        assert cmd.control_tier == settings.CONTROL_TIER_BOUNDARY_TURN
        assert cmd.allow_reverse is False
        assert cmd.speed_pct <= settings.MAX_SAFE_CORNER_SPEED_PCT + 0.5
        if open_side == "open_right":
            assert cmd.wheel_pct >= 95.0
        else:
            assert cmd.wheel_pct <= 5.0

    def test_fast_s_turn_reversal_cancels_old_lock_in_two_opposite_frames(self) -> None:
        """Verify 2 consecutive opposite-curving frames immediately cancel an old LEFT lock on S-bends.

        input: none
        output: None
        """
        from src.control import TurnMemoryPlanner

        planner = TurnMemoryPlanner()
        # 1. Queue and engage a LEFT turn lock
        for _ in range(settings.TURN_MEMORY_CONFIRM_FRAMES + 1):
            planner.update(
                detected=True,
                num_dashes=3,
                near_slope=-0.25,
                far_slope=-0.72,
                bend_metric=0.65,
                lateral_error=-0.10,
                confidence=0.90,
                speed_mps=1.4,
                dt=0.033,
            )
        dec_hold = planner.update(
            detected=False,
            num_dashes=0,
            near_slope=0.0,
            far_slope=0.0,
            bend_metric=0.0,
            lateral_error=0.0,
            confidence=0.1,
            speed_mps=1.0,
            dt=0.033,
        )
        assert dec_hold.executing is True
        assert dec_hold.active_direction == -1

        # 2. Two consecutive frames showing S-bend curving strongly RIGHT -> immediately flips lock!
        for _ in range(settings.S_TURN_FLIP_CONFIRM_FRAMES):
            dec_flip = planner.update(
                detected=True,
                num_dashes=2,
                near_slope=-0.05,
                far_slope=0.58,
                bend_metric=0.52,
                lateral_error=0.05,
                confidence=0.85,
                speed_mps=1.2,
                dt=0.033,
                far_lateral_error=0.55,
            )
        assert dec_flip.executing is False
        assert planner.upcoming_turn is not None
        assert planner.upcoming_turn.direction == 1

    def test_straight_line_dropout_grace_holds_calm_damped_steering(self) -> None:
        """Verify 2-3 brief blind frames on a straightaway hold damped center steering without panic lock.

        input: none
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        dummy_mask = np.zeros((10, 10, 3), dtype=np.uint8)
        straight_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=215.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.95,
                center_points=[(320, 440), (320, 380), (320, 320)],
                dashed_points=[(320, 440), (320, 380), (320, 320)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((320, 440), (320, 380), 0.0, 0.0)],
                near_slope=0.01,
                far_slope=0.01,
                curvature=0.01,
                lateral_error=0.01,
                target_point=(320, 380),
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
        )
        for _ in range(3):
            cmd_s = autopilot.compute_command(straight_vision, dt=0.033)
            assert 48.0 <= cmd_s.wheel_pct <= 52.0

        # Brief 2-frame dash dropout with a noisy side border -> must stay calm near center, NOT snap to 0%/100%
        dropout_vision = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=215.0,
            tracking=LaneTrackingResult(
                detected=False,
                using_turn_memory=False,
                confidence=0.2,
                center_points=[],
                dashed_points=[],
                near_dashed_valid=False,
            ),
            slope=SlopeAnalysis(
                segments=[],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=(320, 380),
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                boundary_x_norm=-0.65,
                boundary_margin=0.65,
                front_wall_distance_norm=0.95,
            ),
        )
        for _ in range(2):
            cmd_drop = autopilot.compute_command(dropout_vision, dt=0.033)
            assert 44.0 <= cmd_drop.wheel_pct <= 56.0
            assert cmd_drop.speed_pct > 0.0

    def test_decoupled_driving_engine_runs_independently_of_slow_gui_consumer(self) -> None:
        """Verify AutonomousEngineLoop executes Vision->Control->UDP cycles even while GUI thread stalls.

        input: none
        output: None
        """
        import time
        import cv2
        import numpy as np
        from src.control import AutonomousEngineLoop
        from src.hardware import FramePacket
        from src.vision import ColorAgnosticVisionPipeline

        frame = np.full((360, 640, 3), (225, 225, 225), dtype=np.uint8)
        frame[:185, :] = (110, 108, 106)
        cv2.line(frame, (125, 359), (210, 195), (20, 20, 20), 8)
        cv2.line(frame, (515, 359), (430, 195), (20, 20, 20), 8)
        for dy in (220, 265, 315):
            cv2.rectangle(frame, (313, dy), (327, dy + 22), (20, 20, 20), -1)

        class _StubGrabber:
            """Fast in-memory grabber yielding fresh numbered frames on every call.

            input: none
            output: initialized stub grabber
            """

            def __init__(self) -> None:
                """Initialize frame counter.

                input: none
                output: None
                """
                self._fid = 0
                self.stale_frames_dropped = 0

            def read_fresh(self, copy: bool = True) -> FramePacket:
                """Return a fresh synthetic FramePacket with incremented frame_id.

                input: copy (bool)
                output: FramePacket with age 0 ms
                """
                self._fid += 1
                return FramePacket(
                    frame=frame.copy() if copy else frame,
                    timestamp=time.monotonic(),
                    frame_id=self._fid,
                    source_fps=30.0,
                    frame_age_ms=1.0,
                )

        class _StubCar:
            """Minimal CarInterface recording dispatched commands.

            input: none
            output: initialized stub car
            """

            def __init__(self) -> None:
                """Initialize command counter and connected state.

                input: none
                output: None
                """
                self.is_connected = True
                self.commands: list[tuple[float, float]] = []

            def send_control(
                self,
                wheel_pct: float,
                speed_pct: float,
                allow_reverse: bool = False,
            ) -> None:
                """Record outgoing steering and speed commands.

                input: wheel_pct (float), speed_pct (float), allow_reverse (bool)
                output: None
                """
                self.commands.append((wheel_pct, speed_pct))

            def emergency_stop(self) -> None:
                """Record neutral emergency stop command.

                input: none
                output: None
                """
                self.commands.append((50.0, 0.0))

        car = _StubCar()
        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        engine = AutonomousEngineLoop(
            grabber=_StubGrabber(),
            vision=ColorAgnosticVisionPipeline(),
            autopilot=autopilot,
            car=car,
            is_live_rc=True,
            loop_interval_sec=0.010,
        )
        engine.start()
        try:
            # Simulate a stalled GUI thread sleeping 0.16 s without ever polling the engine
            time.sleep(0.16)
            assert engine.cycles_executed >= 4
            assert len(car.commands) >= 4
            # Live RC mode automatically activates real_car_latency_ms (~170 ms)
            assert autopilot.latency_compensator.latency_ms >= settings.DEFAULT_REAL_CAR_LATENCY_MS
            snap = engine.get_latest_snapshot()
            assert snap is not None
            assert snap.frame_id >= 4
        finally:
            engine.stop()
        assert engine.is_running is False

    def test_real_vs_sim_latency_compensator_and_live_rc_speed_envelope(self) -> None:
        """Verify LatencyCompensator scales down 5x-15x for REAL_CHASSIS_PROFILE and live RC uses real speeds.

        input: none
        output: None
        """
        from src.control import LatencyCompensator

        sim_comp = LatencyCompensator(latency_ms=170.0, chassis_profile=settings.SIM_CHASSIS_PROFILE)
        real_comp = LatencyCompensator(latency_ms=170.0, chassis_profile=settings.REAL_CHASSIS_PROFILE)
        for _ in range(6):
            sim_comp.record_command(wheel_pct=70.0, speed_pct=30.0, dt=0.033)
            real_comp.record_command(wheel_pct=70.0, speed_pct=30.0, dt=0.033)

        sim_pose = sim_comp.predict_pose()
        real_pose = real_comp.predict_pose()
        assert real_pose.x_fwd_m > 0.0
        # Real mini-RC at 30% (0.27 m/s measured) travels ~2.67x less than simulator (0.72 m/s)
        assert sim_pose.x_fwd_m / max(1e-6, real_pose.x_fwd_m) >= 2.4

        # Autopilot switches cleanly to REAL_CHASSIS_PROFILE and real-car grip-safe speeds when is_live_rc=True
        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        autopilot.configure_source_latency(is_live_rc=True)
        assert autopilot.chassis_profile.name == settings.REAL_CHASSIS_PROFILE.name
        assert autopilot.latency_compensator.chassis_profile.name == settings.REAL_CHASSIS_PROFILE.name
        assert autopilot._speed.is_live_rc is True
        live_spd, _, _ = autopilot._speed.compute_preview_speed(
            near_error=0.0,
            far_error=0.0,
            bend_metric=0.0,
            steering_ratio=0.0,
            confidence=0.95,
            dt=0.033,
            lane_detected=True,
        )
        assert live_spd <= settings.DEFAULT_REAL_MAX_STRAIGHT_SPEED_PCT + 0.1

    def test_temporal_filter_3_frame_relock_and_velocity_decay_on_reject(self) -> None:
        """Verify TemporalLaneFilter requires 3 consecutive outlier frames and decays velocity on each reject.

        input: none
        output: None
        """
        from src.vision.lane_filter import TemporalLaneFilter
        from src.vision.models import LaneTrackingResult, SlopeAnalysis

        filt = TemporalLaneFilter()
        track_ok = LaneTrackingResult(detected=True, using_turn_memory=False, confidence=0.9)
        slope_0 = SlopeAnalysis(
            segments=[],
            near_slope=0.0,
            far_slope=0.0,
            curvature=0.0,
            lateral_error=0.0,
            target_point=(320, 380),
            near_lateral_error=0.0,
            far_lateral_error=0.0,
            near_zone_detected=True,
            far_zone_detected=True,
        )
        filt.update(track_ok, slope_0, dt=0.033)
        # Establish nonzero lateral velocity
        slope_1 = SlopeAnalysis(
            segments=[],
            near_slope=0.0,
            far_slope=0.0,
            curvature=0.0,
            lateral_error=0.10,
            target_point=(340, 380),
            near_lateral_error=0.10,
            far_lateral_error=0.10,
            near_zone_detected=True,
            far_zone_detected=True,
        )
        filt.update(track_ok, slope_1, dt=0.033)
        vel_before = abs(filt._e_near_vel)
        assert vel_before > 0.0

        # Feed huge outlier jump: frames 1 & 2 MUST be rejected and decay velocity; frame 3 re-locks
        outlier_slope = SlopeAnalysis(
            segments=[],
            near_slope=0.0,
            far_slope=0.0,
            curvature=0.0,
            lateral_error=-0.85,
            target_point=(100, 380),
            near_lateral_error=-0.85,
            far_lateral_error=-0.85,
            near_zone_detected=True,
            far_zone_detected=True,
        )
        _, s_rej1 = filt.update(track_ok, outlier_slope, dt=0.033)
        assert s_rej1.outlier_rejected is True
        vel_after_1 = abs(filt._e_near_vel)
        assert vel_after_1 == pytest.approx(vel_before * settings.FILTER_REJECT_VELOCITY_DECAY)

        _, s_rej2 = filt.update(track_ok, outlier_slope, dt=0.033)
        assert s_rej2.outlier_rejected is True
        assert abs(filt._e_near_vel) == pytest.approx(
            vel_after_1 * settings.FILTER_REJECT_VELOCITY_DECAY
        )

        _, s_lock = filt.update(track_ok, outlier_slope, dt=0.033)
        assert s_lock.outlier_rejected is False
        assert s_lock.near_lateral_error == pytest.approx(-0.85)

    def test_inner_edge_protection_no_double_latency_damp_and_trusted_anti_stall(self) -> None:
        """Verify inner-edge cap, zero double-latency gain attenuation, and trusted-only anti-stall floor.

        input: none
        output: None
        """
        from src.control import AdaptiveSpeedController, HybridStanleyPurePursuitController

        ctrl = HybridStanleyPurePursuitController()
        # 1. No double latency gain attenuation when latency_ms > 0
        out_0 = ctrl.compute(
            near_slope=0.25,
            far_slope=0.35,
            curvature_delta=0.10,
            cross_track_error_m=0.15,
            speed_mps=1.2,
            lateral_error=0.25,
            far_lateral_error=0.35,
            latency_ms=0.0,
            dt=0.033,
        )
        ctrl.reset_derivative()
        out_170 = ctrl.compute(
            near_slope=0.25,
            far_slope=0.35,
            curvature_delta=0.10,
            cross_track_error_m=0.15,
            speed_mps=1.2,
            lateral_error=0.25,
            far_lateral_error=0.35,
            latency_ms=170.0,
            dt=0.033,
        )
        assert out_170.wheel_pct == pytest.approx(out_0.wheel_pct)

        # 2. Corner Inner-Edge anti-swing-out hold suppresses opposite swing when approaching near center
        ctrl.reset_derivative()
        out_swing = ctrl.compute(
            near_slope=0.0,
            far_slope=0.45,
            curvature_delta=0.45,
            cross_track_error_m=-0.12,
            speed_mps=1.2,
            lateral_error=-0.22,
            far_lateral_error=0.55,
            dt=0.033,
        )
        # Opposite left swing is capped instead of violently swinging wide left (wheel stays >= 40%)
        assert out_swing.wheel_pct >= 40.0

        # Inner-apex protection: if already hugging inside edge (-0.45), cap extra inward pull
        ctrl.reset_derivative()
        out_apex = ctrl.compute(
            near_slope=0.35,
            far_slope=0.55,
            curvature_delta=0.20,
            cross_track_error_m=-0.25,
            speed_mps=1.2,
            lateral_error=-0.45,
            far_lateral_error=0.60,
            dt=0.033,
        )
        assert out_apex.wheel_pct <= settings.WHEEL_PERCENT_CENTER + (
            settings.INNER_EDGE_APEX_OUTER_CAP_NORM * settings.WHEEL_PERCENT_CENTER
        ) + 5.0

        # 3. AdaptiveSpeedController anti_stall_floor NEVER activates on blind HOLD (lane_detected=False)
        spd_ctrl = AdaptiveSpeedController()
        blind_spd, _, _ = spd_ctrl.compute_preview_speed(
            near_error=0.0,
            far_error=0.0,
            bend_metric=0.6,
            steering_ratio=1.0,
            confidence=0.80,
            dt=0.033,
            lane_detected=False,
            using_turn_memory=False,
            missed_time_sec=0.50,
        )
        assert blind_spd == pytest.approx(0.0)

        # Trusted detected frame at full steering lock keeps forward torque via anti-stall floor
        spd_ctrl.reset()
        trusted_spd, _, _ = spd_ctrl.compute_preview_speed(
            near_error=0.35,
            far_error=0.50,
            bend_metric=0.7,
            steering_ratio=1.0,
            confidence=0.85,
            dt=0.033,
            lane_detected=True,
            using_turn_memory=False,
        )
        assert trusted_spd >= settings.DEFAULT_MIN_CURVE_SPEED_PCT * settings.ANTI_STALL_FLOOR_RATIO - 1.0

    def test_manual_mode_speed_override_scales_forward_and_reverse(self) -> None:
        """Verify ManualInputState.speed_override_pct controls manual forward and reverse speed cleanly.

        input: none
        output: None
        """
        autopilot = AutopilotController(initial_mode=settings.MODE_MANUAL)
        # Default fallback when speed_override_pct is None uses MANUAL_DRIVE_SPEED_PCT (60%)
        cmd_default = autopilot.compute_command(
            vision=None,
            dt=0.033,
            manual_input=ManualInputState(forward=True),
        )
        assert cmd_default.speed_pct == pytest.approx(settings.MANUAL_DRIVE_SPEED_PCT)

        # User slider set to 35% -> forward drives at 35%
        cmd_slow = autopilot.compute_command(
            vision=None,
            dt=0.033,
            manual_input=ManualInputState(forward=True, speed_override_pct=35.0),
        )
        assert cmd_slow.speed_pct == pytest.approx(35.0)

        # User slider set to 90% -> forward drives at 90% and reverse scales proportionally
        cmd_fast = autopilot.compute_command(
            vision=None,
            dt=0.033,
            manual_input=ManualInputState(forward=True, speed_override_pct=90.0),
        )
        assert cmd_fast.speed_pct == pytest.approx(90.0)

        cmd_rev = autopilot.compute_command(
            vision=None,
            dt=0.033,
            manual_input=ManualInputState(backward=True, speed_override_pct=80.0),
        )
        assert cmd_rev.allow_reverse is True
        assert cmd_rev.speed_pct < -40.0

    def test_live_rc_master_speed_scaling_raises_straight_and_cruise_speeds(self) -> None:
        """Verify Live RC Master DRIVE SPEED scaling lifts recommended straight and cruise speed cleanly.

        input: none
        output: None
        """
        from src.gui.widgets.tuning_panel import compute_real_master_scaled_speeds

        cruise_35, max_35, min_35, corner_35 = compute_real_master_scaled_speeds(35.0)
        cruise_65, max_65, min_65, corner_65 = compute_real_master_scaled_speeds(65.0)

        assert cruise_35 == pytest.approx(35.0)
        assert max_35 > cruise_35 > corner_35 >= min_35
        assert cruise_65 > cruise_35
        assert max_65 > max_35
        assert corner_65 >= corner_35

        # Live RC AdaptiveSpeedController accelerates faster on straightaways than tight curves
        profile = TunableProfile(
            real_target_cruise_speed_pct=cruise_65,
            real_max_straight_speed_pct=max_65,
            real_min_curve_speed_pct=min_65,
            real_max_safe_corner_speed_pct=corner_65,
        )
        spd = AdaptiveSpeedController(profile=profile)
        spd.set_live_rc_mode(True)
        straight_val = 0.0
        for _ in range(10):
            straight_val, _, st = spd.compute_preview_speed(
                near_error=0.04,
                far_error=0.05,
                bend_metric=0.05,
                steering_ratio=0.05,
                confidence=0.92,
                dt=0.04,
                lane_detected=True,
                num_dashes=3,
            )
        assert st == settings.SPEED_STATE_STRAIGHT
        assert straight_val > cruise_35

        curve_val, _, st_curve = spd.compute_preview_speed(
            near_error=0.10,
            far_error=0.55,
            bend_metric=0.65,
            steering_ratio=0.50,
            confidence=0.90,
            dt=0.04,
            lane_detected=True,
            far_slope=0.65,
            num_dashes=2,
        )
        assert st_curve in (settings.SPEED_STATE_APPROACHING_TURN, settings.SPEED_STATE_TURNING)
        assert curve_val < straight_val

    def test_apex_hugging_inner_margin_committed_turn_and_gentle_exit_ramp(self) -> None:
        """Verify inside-apex hugging respects inner-wall clearance, decays to center on exit, and exits with gentle speed ramp.

        input: none
        output: None
        """
        from src.vision.models import RoadBoundaryObservation
        import numpy as np

        profile = TunableProfile()
        auto = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)
        dummy_mask = np.zeros((10, 10, 3), dtype=np.uint8)

        # 1. Right turn with ample right-border clearance -> positive apex hug toward inside right
        right_turn_open = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=280,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.92,
                center_points=[(320, 440), (385, 380), (465, 325)],
                dashed_points=[(320, 440), (385, 380), (465, 325)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((320, 440), (385, 380), 1.08, 47.2)],
                near_slope=0.55,
                far_slope=0.75,
                curvature=0.65,
                lateral_error=0.05,
                target_point=(385, 380),
                curvature_delta=0.20,
                cross_track_error_m=0.0,
            ),
            debug_mask=dummy_mask,
            processing_ms=5.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_RIGHT,
                boundary_x_norm=0.75,
                boundary_margin=0.75,
                right_border_x_norm=0.75,
            ),
        )
        for _ in range(5):
            cmd_turn = auto.compute_command(right_turn_open, dt=0.04)
        apex_open = auto.active_apex_hug_offset
        assert apex_open > 0.02
        assert cmd_turn.wheel_pct > 55.0

        # 2. Inner solid border moves dangerously close (right_border_x_norm=0.22 < HARD margin) -> apex hug pulls back!
        right_turn_tight_inner = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=280,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=right_turn_open.tracking,
            slope=right_turn_open.slope,
            debug_mask=dummy_mask,
            processing_ms=5.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_RIGHT,
                boundary_x_norm=0.22,
                boundary_margin=0.22,
                right_border_x_norm=0.22,
            ),
        )
        for _ in range(6):
            auto.compute_command(right_turn_tight_inner, dt=0.04)
        assert auto.active_apex_hug_offset < apex_open * 0.5

        # 3. Straightaway exit -> apex hug decays smoothly back to 0.0 AND speed ramps gently (rate-limited!)
        straight_exit = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=280,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.95,
                center_points=[(320, 440), (320, 380), (320, 320)],
                dashed_points=[(320, 440), (320, 380), (320, 320)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((320, 440), (320, 380), 0.0, 0.0)],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=(320, 380),
            ),
            debug_mask=dummy_mask,
            processing_ms=5.0,
        )
        prev_spd = cmd_turn.speed_pct
        max_single_step_jump = 0.0
        for _ in range(18):
            cmd_ex = auto.compute_command(straight_exit, dt=0.04)
            max_single_step_jump = max(max_single_step_jump, cmd_ex.speed_pct - prev_spd)
            prev_spd = cmd_ex.speed_pct
        assert abs(auto.active_apex_hug_offset) < 0.01
        # Gentle corner-exit ramp must NEVER jump by more than ~2.5% per 40ms frame right out of the corner
        assert max_single_step_jump <= (settings.CORNER_EXIT_ACCEL_PCT_PER_SEC * 0.04) + 1.5

    def test_sub_minimum_radius_hairpin_allows_wide_outside_line_without_inner_cut(self) -> None:
        """Verify tight sub-minimum-radius hairpins bias a wider outside-in arc instead of cutting the inner wall.

        input: none
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        dummy_mask = np.zeros((40, 40), dtype=np.uint8)
        profile = TunableProfile()
        auto = AutopilotController(
            profile=profile,
            initial_mode=settings.MODE_AUTONOMOUS,
        )
        auto.configure_source_latency(is_live_rc=True)
        # Tight right hairpin exceeding car minimum turning radius (curvature=1.10 >= 0.85, far_slope=1.05 >= 0.92)
        # with generous left (outer) clearance (left_border_x_norm=-0.85)
        tight_right_hairpin = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=240,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.92,
                center_points=[(320, 440), (395, 380), (495, 330)],
                dashed_points=[(320, 440), (395, 380), (495, 330)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((320, 440), (395, 380), 1.25, 51.3)],
                near_slope=0.88,
                far_slope=1.05,
                curvature=1.10,
                lateral_error=0.0,
                target_point=(395, 380),
                curvature_delta=0.17,
                cross_track_error_m=0.0,
            ),
            debug_mask=dummy_mask,
            processing_ms=5.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_RIGHT,
                boundary_x_norm=0.55,
                boundary_margin=0.55,
                left_border_x_norm=-0.85,
                right_border_x_norm=0.55,
            ),
        )
        for _ in range(6):
            auto.compute_command(tight_right_hairpin, dt=0.04)
        # On a sub-minimum-radius RIGHT hairpin, racing-line offset must bias LEFT (negative = outside-in), NEVER positive!
        wide_offset_open = auto.active_apex_hug_offset
        assert wide_offset_open < -0.04

        # When outer (left) wall approaches within HARD outer margin (-0.18), wide-line bias pulls back safely!
        tight_right_near_outer = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=240,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=210.0,
            tracking=tight_right_hairpin.tracking,
            slope=tight_right_hairpin.slope,
            debug_mask=dummy_mask,
            processing_ms=5.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                boundary_x_norm=-0.18,
                boundary_margin=0.18,
                left_border_x_norm=-0.18,
                right_border_x_norm=0.85,
            ),
        )
        for _ in range(8):
            auto.compute_command(tight_right_near_outer, dt=0.04)
        assert abs(auto.active_apex_hug_offset) < abs(wide_offset_open) * 0.4

    def test_navigation_intent_voter_multi_frame_consensus_and_anti_reversal_lock(self) -> None:
        """Verify 1-2 noisy frames cannot flip STRAIGHT and committed TURN_RIGHT blocks abrupt LEFT reversals.

        input: none
        output: None
        """
        import numpy as np
        from src.control import NavigationIntentVoter
        from src.vision import RoadBoundaryObservation

        voter = NavigationIntentVoter()
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        def _make_vis(near_s: float, far_s: float, e_n: float, e_f: float, n_dash: int = 3) -> VisionResult:
            """Create a compact synthetic VisionResult for multi-frame intent consensus testing.

            input: near_s (float), far_s (float), e_n (float), e_f (float), n_dash (int)
            output: VisionResult instance
            """
            pts = [(320, 440 - 40 * i) for i in range(n_dash)]
            return VisionResult(
                frame_width=640,
                frame_height=480,
                roi_y_start=250,
                detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
                polarity_setting=settings.POLARITY_AUTO,
                road_luminance=200.0,
                tracking=LaneTrackingResult(
                    detected=n_dash >= 1,
                    using_turn_memory=False,
                    confidence=0.92 if n_dash >= 1 else 0.0,
                    center_points=pts,
                    dashed_points=pts,
                    near_dashed_valid=n_dash >= 1,
                ),
                slope=SlopeAnalysis(
                    segments=[],
                    near_slope=near_s,
                    far_slope=far_s,
                    curvature=far_s - near_s,
                    lateral_error=e_n,
                    target_point=(320, 380),
                    near_lateral_error=e_n,
                    far_lateral_error=e_f,
                ),
                debug_mask=dummy_mask,
                processing_ms=4.0,
                boundary=RoadBoundaryObservation(
                    boundary_visible=True,
                    boundary_side=settings.BOUNDARY_SIDE_LEFT,
                    left_border_x_norm=-0.65,
                    right_border_x_norm=0.65,
                    front_wall_distance_norm=0.90,
                ),
            )

        # 1. Steady straight frames followed by 1 isolated noisy LEFT spike -> stays STRAIGHT!
        for _ in range(4):
            dec = voter.update(_make_vis(0.02, 0.02, 0.0, 0.0), 0.02, 0.02, 0, False, 0)
        assert dec.intent == settings.NAV_INTENT_STRAIGHT
        dec_noise = voter.update(_make_vis(-0.65, -0.70, -0.2, -0.45, n_dash=1), -0.65, -0.70, 0, False, 0)
        assert dec_noise.intent == settings.NAV_INTENT_STRAIGHT

        # 2. Consistent multi-frame RIGHT bend commits TURN_RIGHT
        for _ in range(5):
            dec_r = voter.update(_make_vis(0.45, 0.65, 0.05, 0.35), 0.45, 0.65, 0, False, 1)
        assert dec_r.intent == settings.NAV_INTENT_TURN_RIGHT
        assert dec_r.committed is True

        # 3. Single noisy LEFT wheel command during committed TURN_RIGHT is strictly clamped (no abrupt flip!)
        clamped = voter.apply_anti_reversal_clamp(12.0, dec_r, _make_vis(0.0, 0.0, 0.0, 0.0, n_dash=0))
        assert clamped >= settings.NAV_COMMIT_MIN_RIGHT_WHEEL_PCT

        # 4. Exits committed TURN_RIGHT cleanly ONLY after >= 4 consecutive aligned straight frames
        for _ in range(settings.NAV_INTENT_EXIT_STRAIGHT_FRAMES):
            dec_exit = voter.update(_make_vis(0.03, 0.02, 0.02, 0.01, n_dash=3), 0.03, 0.02, 0, False, 0)
        assert dec_exit.intent == settings.NAV_INTENT_STRAIGHT
        assert dec_exit.committed is False

    def test_single_stray_dash_never_changes_direction_or_flips_committed_turn(self) -> None:
        """Verify an isolated DASH x1 blob cannot vote direction or flip wheel LEFT during committed LOCK RIGHT.

        input: none
        output: None
        """
        import numpy as np
        from src.control import NavigationIntentVoter
        from src.vision import RoadBoundaryObservation

        voter = NavigationIntentVoter()
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        # 1. Commit TURN_RIGHT from verified >= 2 chained dashes
        right_vis = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=250,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=200.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.90,
                center_points=[(350, 440), (430, 390), (520, 345)],
                dashed_points=[(350, 440), (430, 390), (520, 345)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((350, 440), (430, 390), 1.6, 58.0)],
                near_slope=0.55,
                far_slope=0.75,
                curvature=0.20,
                lateral_error=0.20,
                target_point=(430, 390),
                near_lateral_error=0.20,
                far_lateral_error=0.55,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                left_border_x_norm=-0.45,
                front_wall_distance_norm=0.40,
            ),
        )
        for _ in range(5):
            dec = voter.update(right_vis, 0.55, 0.75, 0, False, 1)
        assert dec.intent == settings.NAV_INTENT_TURN_RIGHT
        assert dec.committed is True

        # 2. Stray isolated DASH x1 on extreme left edge (eN = -1.00, mimics 183409 0:00:47)
        stray_single = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=250,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=200.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.75,
                center_points=[(20, 440)],
                dashed_points=[(20, 440)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[],
                near_slope=-0.30,
                far_slope=-0.30,
                curvature=0.0,
                lateral_error=-1.0,
                target_point=(20, 440),
                near_lateral_error=-1.0,
                far_lateral_error=-1.0,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                left_border_x_norm=-0.10,
                front_wall_distance_norm=0.10,
            ),
        )
        for _ in range(4):
            dec_after = voter.update(stray_single, -0.30, -0.30, 0, False, 0)
            assert dec_after.intent == settings.NAV_INTENT_TURN_RIGHT
            assert dec_after.committed is True
            clamped_wheel = voter.apply_anti_reversal_clamp(0.0, dec_after, stray_single)
            assert clamped_wheel >= settings.NAV_COMMIT_MIN_RIGHT_WHEEL_PCT

    def test_blind_stop_triggers_brisk_auto_reverse_and_exits_on_track_reacquire(self) -> None:
        """Verify stalling at 0% speed with zero road vision automatically reverses briskly and resumes on reacquire.

        input: none
        output: None
        """
        # Even with Live RC default auto_recovery_enabled=False, stalling blind at 0% triggers brisk short reverse
        fsm = DrivingStateMachine(auto_recovery_enabled=False)
        fsm.step(
            raw_wheel_pct=70.0,
            raw_speed_pct=25.0,
            lateral_error=0.30,
            lane_detected=True,
            using_turn_memory=False,
            num_dashes=3,
        )
        rev_out = None
        total_blind = settings.BLIND_STOP_REVERSE_TRIGGER_FRAMES + settings.SHORT_REVERSE_PAUSE_FRAMES + 2
        for _ in range(total_blind):
            rev_out = fsm.step(
                raw_wheel_pct=50.0,
                raw_speed_pct=0.0,
                lateral_error=0.0,
                lane_detected=False,
                using_turn_memory=False,
                is_off_track=False,
                num_dashes=0,
                boundary_visible=False,
            )
        assert rev_out is not None
        assert rev_out.drive_state == settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE
        assert rev_out.allow_reverse is True
        assert rev_out.speed_pct < 0.0

        # The instant a solid road border or >= 2 dashes reappear, exit immediately into forward drive
        resume_out = fsm.step(
            raw_wheel_pct=65.0,
            raw_speed_pct=22.0,
            lateral_error=0.10,
            lane_detected=False,
            using_turn_memory=False,
            is_off_track=False,
            num_dashes=0,
            boundary_visible=True,
        )
        assert resume_out.drive_state == settings.DRIVE_STATE_NORMAL
        assert resume_out.allow_reverse is False
        assert resume_out.speed_pct > 0.0

    def test_pre_turn_wide_in_positioning_and_full_lock_inside_sharp_hairpin(self) -> None:
        """Verify upcoming sharp turns bias wide-in outside before entry and command 100% lock inside hairpins.

        input: none
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        # 1. Approaching a sharp RIGHT corner on straight near dashes -> bias OUTSIDE (LEFT, offset < 0)
        approach_vis = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=260,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=200.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.92,
                center_points=[(320, 440), (335, 390), (410, 330)],
                dashed_points=[(320, 440), (335, 390), (410, 330)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((320, 440), (335, 390), 0.30, 16.0)],
                near_slope=0.05,
                far_slope=0.72,
                curvature=0.72,
                lateral_error=0.0,
                target_point=(335, 390),
                near_lateral_error=0.0,
                far_lateral_error=0.52,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                left_border_x_norm=-0.78,
                right_border_x_norm=0.75,
                front_wall_distance_norm=0.85,
            ),
        )
        for _ in range(8):
            auto.compute_command(approach_vis, dt=settings.SIM_DT_SEC)
        assert auto.active_apex_hug_offset < -0.04

        # 2. Outer left wall closing in -> wide-in offset safely scales back toward 0.0
        tight_outer_vis = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=260,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=200.0,
            tracking=approach_vis.tracking,
            slope=approach_vis.slope,
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                left_border_x_norm=-0.18,
                right_border_x_norm=0.85,
                front_wall_distance_norm=0.85,
            ),
        )
        wide_before = auto.active_apex_hug_offset
        for _ in range(8):
            auto.compute_command(tight_outer_vis, dt=settings.SIM_DT_SEC)
        assert abs(auto.active_apex_hug_offset) < abs(wide_before) * 0.5

        # 3. Inside sharp RIGHT hairpin -> command 100% FULL RIGHT LOCK at controlled cornering speed
        hairpin_vis = VisionResult(
            frame_width=640,
            frame_height=480,
            roi_y_start=260,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=200.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.92,
                center_points=[(350, 440), (430, 390), (520, 345)],
                dashed_points=[(350, 440), (430, 390), (520, 345)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((350, 440), (430, 390), 1.60, 58.0)],
                near_slope=0.82,
                far_slope=0.96,
                curvature=0.88,
                lateral_error=0.20,
                target_point=(430, 390),
                near_lateral_error=0.20,
                far_lateral_error=0.68,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                left_border_x_norm=-0.55,
                right_border_x_norm=0.72,
                front_wall_distance_norm=0.55,
            ),
        )
        cmd = auto.compute_command(hairpin_vis, dt=settings.SIM_DT_SEC)
        assert cmd.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MAX)
        assert cmd.speed_pct <= TunableProfile().real_max_safe_corner_speed_pct + 0.1

    def test_back_to_back_180_hairpin_stays_committed_and_s_curve_suppresses_exit_accel(self) -> None:
        """Verify 180-deg double-turns do not exit early when far curvature stays high and S-curves suppress exit accel.

        input: none
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        def _make_vis(
            near_s: float,
            far_s: float,
            curv: float,
            e_n: float,
            e_f: float,
        ) -> VisionResult:
            """Build synthetic VisionResult for back-to-back corner transition testing.

            input: near_s (float), far_s (float), curv (float), e_n (float), e_f (float)
            output: VisionResult instance
            """
            pts = [(320, 440), (345, 390), (390, 340)]
            return VisionResult(
                frame_width=640,
                frame_height=480,
                roi_y_start=260,
                detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
                polarity_setting=settings.POLARITY_AUTO,
                road_luminance=200.0,
                tracking=LaneTrackingResult(
                    detected=True,
                    using_turn_memory=False,
                    confidence=0.92,
                    center_points=pts,
                    dashed_points=pts,
                    near_dashed_valid=True,
                ),
                slope=SlopeAnalysis(
                    segments=[LaneSegment((320, 440), (345, 390), 0.50, 26.0)],
                    near_slope=near_s,
                    far_slope=far_s,
                    curvature=curv,
                    lateral_error=e_n,
                    target_point=(345, 390),
                    near_lateral_error=e_n,
                    far_lateral_error=e_f,
                ),
                debug_mask=dummy_mask,
                processing_ms=4.0,
                boundary=RoadBoundaryObservation(
                    boundary_visible=True,
                    boundary_side=settings.BOUNDARY_SIDE_LEFT,
                    left_border_x_norm=-0.65,
                    right_border_x_norm=0.65,
                    front_wall_distance_norm=0.80,
                ),
            )

        # 1. Commit into first 90-deg RIGHT turn
        for _ in range(5):
            cmd_turn = auto.compute_command(_make_vis(0.58, 0.72, 0.65, 0.15, 0.45), dt=settings.SIM_DT_SEC)
        assert auto.committed_turn_dir == 1
        assert cmd_turn.nav_committed is True

        # 2. Brief near_slope dip after first 90 deg while second 90 deg still curves RIGHT ahead -> stays committed!
        for _ in range(5):
            cmd_mid = auto.compute_command(_make_vis(0.06, 0.58, 0.52, 0.04, 0.44), dt=settings.SIM_DT_SEC)
        assert auto.committed_turn_dir == 1
        assert cmd_mid.nav_committed is True
        assert cmd_mid.speed_pct <= TunableProfile().real_max_safe_corner_speed_pct + 0.1

        # 3. Opposite-direction S-curve (finishing RIGHT -> immediate LEFT ahead) suppresses APEX_ACCEL & stays calm
        auto.reset()
        for _ in range(4):
            auto.compute_command(_make_vis(0.45, 0.50, 0.40, 0.10, 0.25), dt=settings.SIM_DT_SEC)
        for _ in range(4):
            cmd_scurve = auto.compute_command(_make_vis(0.32, -0.58, -0.50, 0.05, -0.45), dt=settings.SIM_DT_SEC)
        assert cmd_scurve.corner_phase != settings.CORNER_PHASE_APEX_ACCEL
        assert cmd_scurve.speed_pct <= TunableProfile().real_max_safe_corner_speed_pct + 0.1
        # Turn 1 inside (+right) becomes Turn 2 outside wide-in entry
        assert auto.active_apex_hug_offset > 0.02

        # 4. Exits commitment cleanly once consecutive frames show straight near AND far dashes
        for _ in range(max(settings.TURN_COMMIT_CLEAR_STREAK, settings.NAV_INTENT_EXIT_STRAIGHT_FRAMES) + 1):
            cmd_exit = auto.compute_command(_make_vis(0.02, 0.02, 0.02, 0.01, 0.01), dt=settings.SIM_DT_SEC)
        assert auto.committed_turn_dir == 0
        assert cmd_exit.nav_committed is False

    def test_live_kturn_counter_steer_reverse_reentry_escalation_and_off_mat_safe_stop(self) -> None:
        """Verify K-turn 100% counter-steer reverse, min duration, 100% forward re-entry, 1.4x escalation, and SAFE_STOP.

        input: none
        output: None
        """
        fsm = DrivingStateMachine(auto_recovery_enabled=True)
        dt = 0.05

        # 1. Establish active RIGHT turn direction before losing sight of the track
        fsm.step(
            raw_wheel_pct=100.0,
            raw_speed_pct=24.0,
            lateral_error=0.25,
            lane_detected=True,
            using_turn_memory=False,
            num_dashes=3,
            dt=dt,
            active_turn_dir=1,
            road_surface_visible=True,
            is_live_rc=True,
        )

        # 2. Trigger K-turn recovery on lost track (RIGHT turn overshoot -> 100% LEFT reverse counter-steer!)
        rev_out = None
        for _ in range(settings.LOST_LANE_TRIGGER_FRAMES + settings.SHORT_REVERSE_PAUSE_FRAMES + 2):
            rev_out = fsm.step(
                raw_wheel_pct=50.0,
                raw_speed_pct=0.0,
                lateral_error=0.0,
                lane_detected=False,
                using_turn_memory=False,
                num_dashes=0,
                boundary_visible=False,
                dt=dt,
                active_turn_dir=0,
                road_surface_visible=True,
                is_live_rc=True,
            )
        assert rev_out is not None
        assert rev_out.drive_state == settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE
        assert rev_out.allow_reverse is True
        assert rev_out.speed_pct < 0.0
        assert rev_out.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MIN)
        assert fsm.recovery_escalation_multiplier == pytest.approx(1.0)

        # 3. Valid dashes BEFORE RECOVERY_MIN_REVERSE_SEC must NOT exit early
        early_out = fsm.step(
            raw_wheel_pct=60.0,
            raw_speed_pct=24.0,
            lateral_error=0.10,
            lane_detected=True,
            using_turn_memory=False,
            num_dashes=3,
            boundary_visible=True,
            dt=dt,
            road_surface_visible=True,
            is_live_rc=True,
        )
        assert early_out.drive_state == settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE
        assert early_out.allow_reverse is True

        # 4. Advance past RECOVERY_MIN_REVERSE_SEC with confirmed dashes -> enters REACQUIRE with 100% RIGHT re-entry
        out = early_out
        for _ in range(20):
            out = fsm.step(
                raw_wheel_pct=60.0,
                raw_speed_pct=24.0,
                lateral_error=0.45,
                lane_detected=True,
                using_turn_memory=False,
                num_dashes=3,
                boundary_visible=True,
                dt=dt,
                road_surface_visible=True,
                is_live_rc=True,
            )
            if out.drive_state == settings.DRIVE_STATE_REACQUIRE:
                break
        assert out.drive_state == settings.DRIVE_STATE_REACQUIRE

        # Step past pause ticks -> verify committed 100% RIGHT forward re-entry at controlled slow speed
        for _ in range(settings.REACQUIRE_PAUSE_FRAMES + 2):
            reentry_out = fsm.step(
                raw_wheel_pct=60.0,
                raw_speed_pct=24.0,
                lateral_error=0.50,
                lane_detected=False,
                using_turn_memory=False,
                num_dashes=0,
                boundary_visible=False,
                dt=dt,
                road_surface_visible=True,
                is_live_rc=True,
            )
        assert reentry_out.drive_state == settings.DRIVE_STATE_REACQUIRE
        assert reentry_out.allow_reverse is False
        assert reentry_out.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MAX)
        assert reentry_out.speed_pct == pytest.approx(settings.RECOVERY_KTURN_REENTRY_SPEED_PCT)

        # 5. Repeated off-mat recoveries (road_surface_visible=False) escalate by 1.4x and latch SAFE_STOP after 3
        fsm_off = DrivingStateMachine(auto_recovery_enabled=True)
        fsm_off.step(
            raw_wheel_pct=100.0,
            raw_speed_pct=24.0,
            lateral_error=0.30,
            lane_detected=True,
            using_turn_memory=False,
            num_dashes=3,
            dt=dt,
            active_turn_dir=1,
            road_surface_visible=True,
            is_live_rc=True,
        )
        observed_multipliers = []
        last_out = None
        for _ in range(400):
            last_out = fsm_off.step(
                raw_wheel_pct=50.0,
                raw_speed_pct=0.0,
                lateral_error=0.0,
                lane_detected=False,
                using_turn_memory=False,
                num_dashes=0,
                boundary_visible=False,
                dt=dt,
                active_turn_dir=0,
                road_surface_visible=False,
                is_live_rc=True,
            )
            if fsm_off.recovery_escalation_multiplier not in observed_multipliers:
                observed_multipliers.append(fsm_off.recovery_escalation_multiplier)
            if last_out.drive_state == settings.DRIVE_STATE_SAFE_STOP:
                break
        assert any(m >= settings.RECOVERY_ESCALATION_FACTOR - 1e-6 for m in observed_multipliers)
        assert last_out is not None
        assert last_out.drive_state == settings.DRIVE_STATE_SAFE_STOP
        assert fsm_off.is_safe_stopped is True
        assert last_out.speed_pct == pytest.approx(settings.SPEED_PERCENT_MIN)
        assert last_out.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_CENTER)
        assert last_out.allow_reverse is False

    def test_stabilize_exits_on_urgent_front_wall_and_single_wall_overrides_stale_lock(self) -> None:
        """Verify STABILIZE yields immediately to urgent full-lock corners and single close wall overrides stale lock.

        input: none
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        # 1. DrivingStateMachine must never choke an urgent bypass_slew=True full-lock corner inside STABILIZE
        fsm = DrivingStateMachine(auto_recovery_enabled=True)
        stab_out = fsm.step(
            raw_wheel_pct=70.0,
            raw_speed_pct=25.0,
            lateral_error=0.95,
            lane_detected=True,
            using_turn_memory=False,
            bypass_slew=False,
        )
        assert stab_out.drive_state == settings.DRIVE_STATE_STABILIZE

        urgent_out = fsm.step(
            raw_wheel_pct=settings.WHEEL_PERCENT_MAX,
            raw_speed_pct=18.0,
            lateral_error=0.97,
            lane_detected=False,
            using_turn_memory=True,
            bypass_slew=True,
            boundary_visible=True,
            is_live_rc=True,
        )
        assert urgent_out.drive_state == settings.DRIVE_STATE_NORMAL
        assert urgent_out.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MAX)

        # 2. Stale LOCK LEFT must NOT drive LEFT straight through a close single LEFT outer solid wall (f=4016)
        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        # First commit LOCK LEFT on verified left-curving dashes
        left_turn_vis = VisionResult(
            frame_width=640,
            frame_height=360,
            roi_y_start=180,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=165.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.90,
                center_points=[(310, 340), (255, 290), (195, 250)],
                dashed_points=[(310, 340), (255, 290), (195, 250)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((310, 340), (255, 290), -1.10, 48.0)],
                near_slope=-0.55,
                far_slope=-0.72,
                curvature=-0.35,
                lateral_error=-0.18,
                target_point=(255, 290),
                near_lateral_error=-0.18,
                far_lateral_error=-0.55,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_RIGHT,
                right_border_x_norm=0.65,
                front_wall_distance_norm=0.80,
            ),
        )
        for _ in range(5):
            auto.compute_command(left_turn_vis, dt=settings.SIM_DT_SEC)

        # Now dashes vanish and a close single LEFT outer wall appears directly ahead (d=0.15)
        left_wall_vis = VisionResult(
            frame_width=640,
            frame_height=360,
            roi_y_start=180,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=165.0,
            tracking=LaneTrackingResult(
                detected=False,
                using_turn_memory=False,
                confidence=0.0,
                center_points=[],
                dashed_points=[],
                near_dashed_valid=False,
            ),
            slope=SlopeAnalysis(
                segments=[],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=None,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                left_border_x_norm=-0.45,
                right_border_x_norm=None,
                boundary_margin=0.45,
                front_wall_distance_norm=0.15,
            ),
        )
        cmd = auto.compute_command(left_wall_vis, dt=settings.SIM_DT_SEC)
        assert cmd.control_tier == settings.CONTROL_TIER_BOUNDARY_TURN
        assert cmd.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MAX)

    def test_corridor_right_turn_suppresses_inside_en_tug_of_war(self) -> None:
        """Verify negative inside eN does not fight positive eF during a committed RIGHT turn.

        input: self
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        # Commit LOCK RIGHT with slight inside-of-dash offset (eN=-0.35) and strong right lookahead (eF=+0.65)
        right_turn_vis = VisionResult(
            frame_width=640,
            frame_height=360,
            roi_y_start=180,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=165.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.90,
                center_points=[(210, 340), (350, 290), (528, 235)],
                dashed_points=[(210, 340), (350, 290), (528, 235)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((210, 340), (350, 290), 0.35, 50.0)],
                near_slope=0.35,
                far_slope=0.68,
                curvature=0.45,
                lateral_error=-0.35,
                target_point=(350, 290),
                near_lateral_error=-0.35,
                far_lateral_error=0.65,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_RIGHT,
                left_border_x_norm=-0.75,
                right_border_x_norm=0.65,
                front_wall_distance_norm=0.80,
            ),
        )
        wheels = []
        for _ in range(8):
            cmd = auto.compute_command(right_turn_vis, dt=settings.SIM_DT_SEC)
            wheels.append(cmd.wheel_pct)

        assert min(wheels) > settings.WHEEL_PERCENT_CENTER
        assert wheels[-1] > 70.0

    def test_corridor_left_turn_mirrored_suppresses_inside_en_tug_of_war(self) -> None:
        """Verify positive inside eN does not fight negative eF during a committed LEFT turn.

        input: self
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        left_turn_vis = VisionResult(
            frame_width=640,
            frame_height=360,
            roi_y_start=180,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=165.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.90,
                center_points=[(400, 340), (290, 290), (144, 235)],
                dashed_points=[(400, 340), (290, 290), (144, 235)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((400, 340), (290, 290), -0.35, 50.0)],
                near_slope=-0.35,
                far_slope=-0.65,
                curvature=-0.45,
                lateral_error=0.25,
                target_point=(290, 290),
                near_lateral_error=0.25,
                far_lateral_error=-0.55,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                left_border_x_norm=-0.65,
                right_border_x_norm=0.75,
                front_wall_distance_norm=0.80,
            ),
        )
        wheels = []
        for _ in range(8):
            cmd = auto.compute_command(left_turn_vis, dt=settings.SIM_DT_SEC)
            wheels.append(cmd.wheel_pct)

        assert max(wheels) < settings.WHEEL_PERCENT_CENTER
        assert wheels[-1] < 30.0

    def test_boundary_guided_turn_right_never_drops_below_center(self) -> None:
        """Verify BOUNDARY_GUIDED_TURN (RIGHT) stays monotonically right when inner border is safe.

        input: self
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        # First commit LOCK RIGHT on genuine right-curving dashes
        commit_vis = VisionResult(
            frame_width=640,
            frame_height=360,
            roi_y_start=180,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=165.0,
            tracking=LaneTrackingResult(
                detected=True,
                using_turn_memory=False,
                confidence=0.90,
                center_points=[(310, 340), (390, 290), (490, 240)],
                dashed_points=[(310, 340), (390, 290), (490, 240)],
                near_dashed_valid=True,
            ),
            slope=SlopeAnalysis(
                segments=[LaneSegment((310, 340), (390, 290), 0.55, 50.0)],
                near_slope=0.55,
                far_slope=0.72,
                curvature=0.50,
                lateral_error=0.10,
                target_point=(390, 290),
                near_lateral_error=0.10,
                far_lateral_error=0.60,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                left_border_x_norm=-0.50,
                right_border_x_norm=0.70,
                front_wall_distance_norm=0.75,
            ),
        )
        for _ in range(5):
            auto.compute_command(commit_vis, dt=settings.SIM_DT_SEC)

        # Near dashes leave FOV while safe inner wall remains; moderate negative eN must NOT drop wheel < 50%
        boundary_vis = VisionResult(
            frame_width=640,
            frame_height=360,
            roi_y_start=180,
            detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
            polarity_setting=settings.POLARITY_AUTO,
            road_luminance=165.0,
            tracking=LaneTrackingResult(
                detected=False,
                using_turn_memory=False,
                confidence=0.0,
                center_points=[],
                dashed_points=[],
                near_dashed_valid=False,
            ),
            slope=SlopeAnalysis(
                segments=[],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=-0.35,
                target_point=None,
                near_lateral_error=-0.35,
                far_lateral_error=0.50,
            ),
            debug_mask=dummy_mask,
            processing_ms=4.0,
            boundary=RoadBoundaryObservation(
                boundary_visible=True,
                boundary_side=settings.BOUNDARY_SIDE_LEFT,
                left_border_x_norm=-0.45,
                right_border_x_norm=0.62,
                boundary_margin=0.45,
                front_wall_distance_norm=0.60,
            ),
        )
        for _ in range(5):
            cmd = auto.compute_command(boundary_vis, dt=settings.SIM_DT_SEC)
            assert cmd.control_tier == settings.CONTROL_TIER_BOUNDARY_TURN
            assert cmd.wheel_pct >= settings.WHEEL_PERCENT_CENTER + settings.BOUNDARY_TURN_MIN_OFFSET_PCT

    def test_back_to_back_180_double_right_and_scurve_continuous_without_stabilize(self) -> None:
        """Verify 180-deg double-right and right-to-left S-curve transition smoothly without STABILIZE.

        input: self
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        profile = TunableProfile()
        auto = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        def _make_vis(
            near_s: float,
            far_s: float,
            e_n: float,
            e_f: float,
            curv: float,
        ) -> VisionResult:
            """Build a synthetic VisionResult for back-to-back cornering tests.

            input: near_s (float), far_s (float), e_n (float), e_f (float), curv (float)
            output: VisionResult
            """
            return VisionResult(
                frame_width=640,
                frame_height=360,
                roi_y_start=180,
                detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
                polarity_setting=settings.POLARITY_AUTO,
                road_luminance=165.0,
                tracking=LaneTrackingResult(
                    detected=True,
                    using_turn_memory=False,
                    confidence=0.90,
                    center_points=[(320, 340), (350, 290), (420, 240)],
                    dashed_points=[(320, 340), (350, 290), (420, 240)],
                    near_dashed_valid=True,
                ),
                slope=SlopeAnalysis(
                    segments=[LaneSegment((320, 340), (350, 290), near_s, 50.0)],
                    near_slope=near_s,
                    far_slope=far_s,
                    curvature=curv,
                    lateral_error=e_n,
                    target_point=(350, 290),
                    near_lateral_error=e_n,
                    far_lateral_error=e_f,
                ),
                debug_mask=dummy_mask,
                processing_ms=4.0,
                boundary=RoadBoundaryObservation(
                    boundary_visible=True,
                    boundary_side=settings.BOUNDARY_SIDE_LEFT,
                    left_border_x_norm=-0.70,
                    right_border_x_norm=0.70,
                    front_wall_distance_norm=0.80,
                ),
            )

        # 1. Enter first 90-deg RIGHT corner
        first_right = _make_vis(near_s=0.52, far_s=0.72, e_n=0.10, e_f=0.62, curv=0.55)
        for _ in range(5):
            cmd = auto.compute_command(first_right, dt=settings.SIM_DT_SEC)
            assert cmd.drive_state != settings.DRIVE_STATE_STABILIZE

        # 2. Brief near_slope dip between back-to-back 90+90=180-deg RIGHT corners -> stay right, no STABILIZE
        mid_180 = _make_vis(near_s=0.12, far_s=0.66, e_n=-0.30, e_f=0.62, curv=0.52)
        for _ in range(4):
            cmd = auto.compute_command(mid_180, dt=settings.SIM_DT_SEC)
            assert cmd.drive_state != settings.DRIVE_STATE_STABILIZE
            assert cmd.wheel_pct > 65.0

        # 3. Immediate S-curve flip to opposite LEFT turn -> smooth transition, no STABILIZE, no straight speed spike
        scurve_left = _make_vis(near_s=-0.42, far_s=-0.68, e_n=-0.25, e_f=-0.62, curv=-0.55)
        for _ in range(6):
            cmd = auto.compute_command(scurve_left, dt=settings.SIM_DT_SEC)
            assert cmd.drive_state != settings.DRIVE_STATE_STABILIZE
        assert cmd.wheel_pct < 38.0
        assert cmd.speed_pct < profile.real_max_straight_speed_pct

    def test_fixed_row_dash_pop_stability_and_full_sim_lap_steering_smoothness(self) -> None:
        """Verify fixed-row sampling prevents dash-pop spikes and full sim lap has low steering jitter.

        input: self
        output: None
        """
        from src.config import ProfileManager
        from src.simulation import SimCarInterface
        from src.vision import SlopeAnalyzer

        # 1. Fixed-row polynomial sampling must stay smooth when the bottom-most dash exits the ROI
        analyzer = SlopeAnalyzer()
        full_chain = [(320, 445), (345, 395), (390, 345), (455, 295)]
        popped_chain = [(345, 395), (390, 345), (455, 295)]
        full_tracking = LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=0.92,
            center_points=full_chain,
            dashed_points=full_chain,
            near_dashed_valid=True,
        )
        popped_tracking = LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=0.92,
            center_points=popped_chain,
            dashed_points=popped_chain,
            near_dashed_valid=True,
        )
        before = analyzer.analyze(full_tracking, frame_width=640, frame_height=480, roi_y_start=200)
        after = analyzer.analyze(popped_tracking, frame_width=640, frame_height=480, roi_y_start=200)
        assert abs(after.near_lateral_error - before.near_lateral_error) < 0.08

        # 2. Full simulated lap must achieve >=1 lap, 0 off-track, fast time, and low mean |delta_wheel|
        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        sim = SimCarInterface()
        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        auto = AutopilotController(
            profile=profile,
            initial_mode=settings.MODE_AUTONOMOUS,
            auto_recovery_enabled=True,
        )
        wheels: List[float] = []
        with sim:
            snap = sim.reset()
            for _ in range(int(round(settings.RACE_DURATION_SEC / settings.SIM_DT_SEC))):
                vision = pipeline.process(snap.fpv_frame)
                cmd = auto.compute_command(
                    vision=vision,
                    dt=settings.SIM_DT_SEC,
                    is_off_track=snap.state.is_off_track,
                    off_track_side=snap.state.cross_track_error_m,
                )
                wheels.append(cmd.wheel_pct)
                auto.apply_to_car(sim, cmd)
                snap = sim.step(dt=settings.SIM_DT_SEC)
                if snap.state.laps_completed >= 1:
                    break

        deltas = [abs(wheels[i] - wheels[i - 1]) for i in range(1, len(wheels))]
        mean_delta_wheel = sum(deltas) / max(1, len(deltas))
        assert snap.state.laps_completed >= 1
        assert snap.state.off_track_violations == 0
        assert snap.state.elapsed_time_sec < 22.0
        assert mean_delta_wheel < 6.0

    def test_live_rc_progressive_50_to_ramp_to_100_chained_turns_and_no_case2a_flip(self) -> None:
        """Verify Live RC drives 50% straight, ramps into turn, holds 100%/0% through chained turns, and resists Case 2A flips.

        input: self
        output: None
        """
        import numpy as np
        from src.vision import RoadBoundaryObservation

        auto = AutopilotController(profile=TunableProfile(), initial_mode=settings.MODE_AUTONOMOUS)
        auto.configure_source_latency(is_live_rc=True)
        dummy_mask = np.zeros((20, 20), dtype=np.uint8)

        def _vis(
            ns: float,
            fs: float,
            en: float,
            ef: float,
            curv: float,
            ndv: bool = True,
            lb: float = -0.70,
            rb: float = 0.70,
        ) -> VisionResult:
            """Create a synthetic VisionResult for progressive turn-profile verification.

            input: ns (float), fs (float), en (float), ef (float), curv (float), ndv (bool), lb (float), rb (float)
            output: VisionResult
            """
            pts = [(320, 340), (340, 290), (400, 240)] if ndv else []
            return VisionResult(
                frame_width=640,
                frame_height=360,
                roi_y_start=180,
                detected_polarity=settings.POLARITY_DARK_ON_LIGHT,
                polarity_setting=settings.POLARITY_AUTO,
                road_luminance=165.0,
                tracking=LaneTrackingResult(
                    detected=ndv,
                    using_turn_memory=False,
                    confidence=0.92 if ndv else 0.0,
                    center_points=pts,
                    dashed_points=pts,
                    near_dashed_valid=ndv,
                ),
                slope=SlopeAnalysis(
                    segments=[LaneSegment((320, 340), (340, 290), ns, 50.0)] if ndv else [],
                    near_slope=ns,
                    far_slope=fs,
                    curvature=curv,
                    lateral_error=en,
                    target_point=(340, 290) if ndv else None,
                    near_lateral_error=en,
                    far_lateral_error=ef,
                ),
                debug_mask=dummy_mask,
                processing_ms=4.0,
                boundary=RoadBoundaryObservation(
                    boundary_visible=True,
                    boundary_side=settings.BOUNDARY_SIDE_RIGHT,
                    left_border_x_norm=lb,
                    right_border_x_norm=rb,
                    front_wall_distance_norm=0.75,
                ),
            )

        # 1. Calm straight -> exact 50.0%
        straight_v = _vis(0.01, 0.02, 0.02, 0.02, 0.01)
        for _ in range(4):
            cmd = auto.compute_command(straight_v, dt=settings.SIM_DT_SEC)
        assert cmd.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_CENTER)

        # 2. Turn approach -> rises moderately above 50% (progressive entry)
        approach_v = _vis(0.14, 0.48, 0.05, 0.38, 0.35)
        for _ in range(4):
            cmd = auto.compute_command(approach_v, dt=settings.SIM_DT_SEC)
        assert 55.0 < cmd.wheel_pct < 90.0

        # 3. Sharp RIGHT turn -> breaks cleanly to 100% full lock and holds through chained 2nd RIGHT turn
        sharp_r = _vis(0.50, 0.72, -0.25, 0.65, 0.55)
        for _ in range(4):
            cmd = auto.compute_command(sharp_r, dt=settings.SIM_DT_SEC)
            assert cmd.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MAX)

        chained_r = _vis(0.18, 0.66, -0.35, 0.62, 0.52)
        for _ in range(4):
            cmd = auto.compute_command(chained_r, dt=settings.SIM_DT_SEC)
            assert cmd.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MAX)

        # 4. 1-frame dash blink mid-RIGHT-turn with lb=-1.0, rb=+0.63 (f=52 bug) -> NEVER counter-steers LEFT!
        blink_v = _vis(0.0, 0.0, -0.25, 0.41, 0.0, ndv=False, lb=-1.0, rb=0.63)
        cmd_blink = auto.compute_command(blink_v, dt=settings.SIM_DT_SEC)
        assert cmd_blink.wheel_pct > settings.WHEEL_PERCENT_CENTER

        # 5. Exit straight -> returns cleanly back toward 50.0%
        for _ in range(8):
            cmd_exit = auto.compute_command(straight_v, dt=settings.SIM_DT_SEC)
        assert abs(cmd_exit.wheel_pct - settings.WHEEL_PERCENT_CENTER) <= 3.0

        # 6. Opposite sharp LEFT turn -> breaks cleanly to 0% full left lock
        sharp_l = _vis(-0.50, -0.72, 0.25, -0.65, -0.55)
        for _ in range(5):
            cmd_l = auto.compute_command(sharp_l, dt=settings.SIM_DT_SEC)
        assert cmd_l.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_MIN)
