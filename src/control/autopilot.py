"""Unified AutopilotController arbitrating Autonomous, Manual, and Emergency Stop.

Description:
    Combines ``PIDSteeringController``, ``AdaptiveSpeedController``, manual
    WASD/Arrow keyboard driving, mode switching, and latched Emergency Stop
    safety into a single controller driving any ``CarInterface`` backend.
"""

from dataclasses import replace
import math
from typing import Optional, Tuple

from src.config import TunableProfile, settings
from src.config.settings import ChassisKinematicsProfile
from src.control.hybrid_controller import HybridStanleyPurePursuitController
from src.control.latency_compensator import LatencyCompensator
from src.control.models import ControlCommand, ManualInputState
from src.control.navigation_intent import NavigationIntentDecision, NavigationIntentVoter
from src.control.pid_controller import PIDSteeringController
from src.control.racing_line import RacingLinePlan, RacingLinePlanner
from src.control.speed_controller import AdaptiveSpeedController
from src.control.state_machine import DrivingStateMachine
from src.control.turn_memory import BufferedTurn, TurnMemoryPlanner
from src.hardware.car_interface import CarInterface
from src.vision.models import VisionResult


class AutopilotController:
    """High-level control arbiter for Autonomous, Manual, and Emergency Stop modes.

    Description:
        Guarantees safe mode transitions (resetting PID state when toggling
        modes), enforces latched emergency stops until explicitly cleared, and
        outputs consistent ``ControlCommand`` objects across Simulation,
        Recorded Video evaluation, and Live RC Car operation.

    Args:
        profile (Optional[TunableProfile]): Active PID and speed configuration.
        initial_mode (str): Startup mode (``AUTONOMOUS``, ``MANUAL``, or ``STOPPED``).
    """

    def __init__(
        self,
        profile: Optional[TunableProfile] = None,
        initial_mode: str = settings.MODE_AUTONOMOUS,
        auto_recovery_enabled: bool = True,
    ) -> None:
        """Initialize steering PID, adaptive speed scheduler, state machine, and mode.

        Description:
            Instantiates sub-controllers, the 4-state driving supervisor, and
            sets the initial operating mode.

        Args:
            profile (Optional[TunableProfile]): Optional tuning profile.
            initial_mode (str): Starting control mode.
            auto_recovery_enabled (bool): Permit controlled reverse recovery
                when off-track or suffering sustained lane loss.

        Returns:
            None.
        """
        self._profile: TunableProfile = profile if profile is not None else TunableProfile()
        self._hybrid: HybridStanleyPurePursuitController = HybridStanleyPurePursuitController(
            self._profile
        )
        self._pid: PIDSteeringController = PIDSteeringController(self._profile)
        self._speed: AdaptiveSpeedController = AdaptiveSpeedController(self._profile)
        self._fsm: DrivingStateMachine = DrivingStateMachine(
            auto_recovery_enabled=auto_recovery_enabled
        )
        self._turn_memory: TurnMemoryPlanner = TurnMemoryPlanner()
        self._nav_voter: NavigationIntentVoter = NavigationIntentVoter()
        self._racing_line: RacingLinePlanner = RacingLinePlanner()
        self._latency_comp: LatencyCompensator = LatencyCompensator(
            latency_ms=self._profile.system_latency_ms
        )
        self._mode: str = initial_mode
        self._emergency_stopped: bool = initial_mode == settings.MODE_STOPPED
        self._prev_curvature: Optional[float] = None
        self._last_speed_pct: float = settings.SPEED_PERCENT_MIN
        self._last_wheel_pct: float = settings.WHEEL_PERCENT_CENTER
        self._prev_missed_time_sec: float = 0.0
        self._prev_drive_state: str = settings.DRIVE_STATE_NORMAL
        self._prev_control_tier: str = settings.CONTROL_TIER_DASHED_TRACK
        self._chassis: ChassisKinematicsProfile = settings.SIM_CHASSIS_PROFILE
        self._committed_turn_dir: int = 0
        self._turn_commit_frames: int = 0
        self._turn_clear_streak: int = 0
        self._commit_opposite_streak: int = 0
        self._straight_dropout_frames: int = 0
        self._was_calm_straight: bool = False
        self._is_live_rc_source: bool = False
        self._smooth_near_slope: Optional[float] = None
        self._smooth_far_slope: Optional[float] = None
        self._straight_smooth_wheel: float = settings.WHEEL_PERCENT_CENTER
        self._straight_outlier_streak: int = 0
        self._in_straight_lock: bool = False
        self._apex_hug_offset: float = 0.0
        self._smooth_output_wheel: float = settings.WHEEL_PERCENT_CENTER
        self._live_lock_dir: int = 0
        self._live_lock_straight_streak: int = 0
        self._live_lock_opposite_streak: int = 0
        self._live_lock_inner_breach_streak: int = 0
        self._live_lock_blind_frames: int = 0
        self._live_kturn_frames: int = 0
        self._live_kturn_dir: int = 0
        self._live_wall_handoff_streak: int = 0

    @property
    def mode(self) -> str:
        """Return the currently active driving mode badge string.

        Description:
            Returns ``STOPPED`` whenever emergency stop is latched.

        Args:
            None.

        Returns:
            str: ``AUTONOMOUS``, ``MANUAL``, or ``STOPPED``.
        """
        if self._emergency_stopped:
            return settings.MODE_STOPPED
        return self._mode

    @property
    def is_emergency_stopped(self) -> bool:
        """Return True if emergency stop is currently latched.

        Description:
            Used by GUI warning indicators and safety interlocks.

        Args:
            None.

        Returns:
            bool: Emergency stop latch state.
        """
        return self._emergency_stopped

    @property
    def drive_state(self) -> str:
        """Return the current autonomous driving state machine state.

        Description:
            Reports ``NORMAL_DRIVE``, ``STABILIZE``, ``RECOVERY_REVERSE``, or
            ``REACQUIRE`` for HUD badges and verification tests.

        Args:
            None.

        Returns:
            str: Active driving state identifier.
        """
        return self._fsm.state

    @property
    def recovery_escalation_multiplier(self) -> float:
        """Return active anti-loop reverse-recovery escalation multiplier from the driving state machine.

        input: none
        output: float escalation multiplier >= 1.0
        """
        return self._fsm.recovery_escalation_multiplier

    @property
    def is_safe_stopped(self) -> bool:
        """Return True when the autonomous supervisor latched SAFE_STOP after repeated off-mat recoveries.

        input: none
        output: bool True if state machine is in DRIVE_STATE_SAFE_STOP
        """
        return self._fsm.is_safe_stopped

    @property
    def active_apex_hug_offset(self) -> float:
        """Return currently smoothed racing-line lateral target offset (positive right, negative left, 0.0 center).

        input: none
        output: signed lateral target offset float
        """
        return self._racing_line.current_offset

    @property
    def active_racing_line_phase(self) -> str:
        """Return the active 4-phase F1 racing line phase identifier.

        input: none
        output: phase string (STRAIGHT, APPROACH_OUTSIDE, LATE_APEX_TURN, or EXIT_OR_CHAIN)
        """
        return self._racing_line.phase

    @property
    def last_racing_line_plan(self) -> RacingLinePlan:
        """Return the most recently computed RacingLinePlan from the 4-phase planner.

        input: none
        output: RacingLinePlan dataclass
        """
        return self._racing_line.last_plan

    @property
    def committed_turn_dir(self) -> int:
        """Return active hard turn commitment direction (-1 LEFT, +1 RIGHT, 0 NONE).

        Description:
            Latched during sharp 90-degree corners and hairpins so momentary
            dash loss mid-turn holds strong committed steering and never flips.

        Args:
            None.

        Returns:
            int: ``-1`` (left), ``+1`` (right), or ``0`` (uncommitted).
        """
        return self._committed_turn_dir

    @property
    def auto_recovery_enabled(self) -> bool:
        """Return True if controlled off-track reverse recovery is enabled.

        Description:
            Proxies the ``DrivingStateMachine`` recovery safety toggle.

        Args:
            None.

        Returns:
            bool: Auto-recovery reverse toggle flag.
        """
        return self._fsm.auto_recovery_enabled

    def set_auto_recovery_enabled(self, enabled: bool) -> None:
        """Enable or disable controlled reverse recovery dynamically.

        Description:
            Used by the Mission Control GUI toggle to opt in/out of reverse
            recovery on physical RC hardware.

        Args:
            enabled (bool): New auto-recovery reverse state.

        Returns:
            None.
        """
        self._fsm.auto_recovery_enabled = enabled

    @property
    def upcoming_turn(self) -> Optional[BufferedTurn]:
        """Return currently buffered upcoming turn from TurnMemoryPlanner if any.

        input: none
        output: Optional[BufferedTurn] queued turn or None
        """
        return self._turn_memory.upcoming_turn

    @property
    def latency_compensator(self) -> LatencyCompensator:
        """Return active LatencyCompensator instance for inspection or testing.

        input: none
        output: LatencyCompensator object
        """
        return self._latency_comp

    @property
    def navigation_intent(self) -> str:
        """Return active multi-frame consensus navigation intent (STRAIGHT, TURN_RIGHT, or TURN_LEFT).

        input: none
        output: navigation intent label string
        """
        return self._nav_voter.active_intent

    def configure_source_latency(
        self,
        is_live_rc: bool,
        measured_frame_age_ms: Optional[float] = None,
    ) -> float:
        """Select active latency, physical chassis profile, and speed envelope for real RC vs simulation.

        input: is_live_rc (bool), measured_frame_age_ms (Optional[float]) live measured frame age in ms
        output: resulting active latency compensation duration in milliseconds
        """
        self._is_live_rc_source = bool(is_live_rc)
        if self._is_live_rc_source:
            self._chassis = replace(
                settings.REAL_CHASSIS_PROFILE,
                wheelbase_m=self._profile.real_wheelbase_m,
            )
            base_ms = self._profile.real_car_latency_ms
            if measured_frame_age_ms is not None and measured_frame_age_ms > 0.0:
                target_ms = max(base_ms, float(measured_frame_age_ms))
            else:
                target_ms = base_ms
        else:
            self._chassis = settings.SIM_CHASSIS_PROFILE
            target_ms = (
                self._profile.system_latency_ms
                if self._profile.system_latency_ms > 0.0
                else self._profile.sim_latency_ms
            )
        self._latency_comp.set_chassis_profile(self._chassis)
        self._hybrid.set_chassis_profile(self._chassis)
        self._speed.set_live_rc_mode(self._is_live_rc_source)
        self._latency_comp.set_latency_ms(target_ms)
        return self._latency_comp.latency_ms

    @property
    def chassis_profile(self) -> ChassisKinematicsProfile:
        """Return active physical chassis kinematics profile.

        input: none
        output: active ChassisKinematicsProfile dataclass
        """
        return self._chassis

    def update_profile(self, profile: TunableProfile) -> None:
        """Propagate live parameter updates to steering, speed, and source-aware latency compensator.

        input: profile (TunableProfile)
        output: None
        """
        self._profile = profile
        self._hybrid.update_profile(profile)
        self._pid.update_profile(profile)
        self._speed.update_profile(profile)
        self.configure_source_latency(is_live_rc=self._is_live_rc_source)

    def set_mode(self, mode: str) -> None:
        """Switch explicitly to AUTONOMOUS, MANUAL, or STOPPED mode.

        Description:
            Clears PID accumulator on transitions and clears the emergency stop
            latch when explicitly switching into AUTONOMOUS or MANUAL.

        Args:
            mode (str): Target mode constant from ``settings``.

        Returns:
            None.
        """
        valid_modes = (
            settings.MODE_AUTONOMOUS,
            settings.MODE_MANUAL,
            settings.MODE_STOPPED,
        )
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode '{mode}'. Expected one of {valid_modes}.")

        if mode == settings.MODE_STOPPED:
            self.trigger_emergency_stop()
            return

        self._emergency_stopped = False
        self._mode = mode
        self._pid.reset()
        self._hybrid.reset_derivative()
        self._speed.reset()
        self._fsm.reset()
        self._turn_memory.reset()
        self._nav_voter.reset()
        self._racing_line.reset()
        self._latency_comp.reset()
        self._prev_curvature = None
        self._last_speed_pct = settings.SPEED_PERCENT_MIN
        self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER
        self._prev_missed_time_sec = 0.0
        self._prev_drive_state = settings.DRIVE_STATE_NORMAL
        self._prev_control_tier = settings.CONTROL_TIER_DASHED_TRACK
        self._committed_turn_dir = 0
        self._turn_commit_frames = 0
        self._turn_clear_streak = 0
        self._commit_opposite_streak = 0
        self._straight_dropout_frames = 0
        self._was_calm_straight = False
        self._smooth_near_slope = None
        self._apex_hug_offset = 0.0
        self._smooth_far_slope = None
        self._straight_smooth_wheel = settings.WHEEL_PERCENT_CENTER
        self._straight_outlier_streak = 0
        self._in_straight_lock = False
        self._smooth_output_wheel = settings.WHEEL_PERCENT_CENTER
        self._live_lock_dir = 0
        self._live_lock_straight_streak = 0
        self._live_lock_opposite_streak = 0
        self._live_lock_inner_breach_streak = 0
        self._live_lock_blind_frames = 0
        self._live_kturn_frames = 0
        self._live_kturn_dir = 0
        self._live_wall_handoff_streak = 0

    def toggle_auto_manual(self) -> str:
        """Toggle instantly between AUTONOMOUS and MANUAL control modes.

        Description:
            If currently emergency-stopped, resumes safely into MANUAL mode
            first so the car never bolts unexpectedly without operator intent.

        Args:
            None.

        Returns:
            str: Resulting active mode string.
        """
        if self._emergency_stopped:
            self.set_mode(settings.MODE_MANUAL)
            return self.mode
        next_mode = (
            settings.MODE_MANUAL
            if self._mode == settings.MODE_AUTONOMOUS
            else settings.MODE_AUTONOMOUS
        )
        self.set_mode(next_mode)
        return self.mode

    def trigger_emergency_stop(self) -> None:
        """Latch emergency stop immediately and clear PID state.

        Description:
            Forces all subsequent ``compute_command`` calls to output neutral
            stop+center until explicitly cleared via ``set_mode`` or
            ``clear_emergency_stop``.

        Args:
            None.

        Returns:
            None.
        """
        self._emergency_stopped = True
        self._pid.reset()
        self._hybrid.reset_derivative()
        self._speed.reset()
        self._fsm.reset()
        self._turn_memory.reset()
        self._nav_voter.reset()
        self._racing_line.reset()
        self._latency_comp.reset()
        self._prev_curvature = None
        self._last_speed_pct = settings.SPEED_PERCENT_MIN
        self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER
        self._prev_missed_time_sec = 0.0
        self._prev_drive_state = settings.DRIVE_STATE_NORMAL
        self._prev_control_tier = settings.CONTROL_TIER_DASHED_TRACK
        self._committed_turn_dir = 0
        self._turn_commit_frames = 0
        self._turn_clear_streak = 0
        self._commit_opposite_streak = 0
        self._straight_dropout_frames = 0
        self._was_calm_straight = False
        self._smooth_near_slope = None
        self._apex_hug_offset = 0.0
        self._smooth_far_slope = None
        self._straight_smooth_wheel = settings.WHEEL_PERCENT_CENTER
        self._straight_outlier_streak = 0
        self._in_straight_lock = False
        self._smooth_output_wheel = settings.WHEEL_PERCENT_CENTER
        self._live_lock_dir = 0
        self._live_lock_straight_streak = 0
        self._live_lock_opposite_streak = 0
        self._live_lock_inner_breach_streak = 0
        self._live_lock_blind_frames = 0
        self._live_kturn_frames = 0
        self._live_kturn_dir = 0
        self._live_wall_handoff_streak = 0

    def clear_emergency_stop(self, resume_mode: str = settings.MODE_MANUAL) -> None:
        """Release emergency stop latch and enter the requested operating mode.

        Description:
            Provides controlled recovery after an emergency stop event.

        Args:
            resume_mode (str): Target mode after clearing stop (default MANUAL).

        Returns:
            None.
        """
        self.set_mode(resume_mode)

    def reset(self) -> None:
        """Reset internal PID temporal memory without changing active mode.

        Description:
            Invoked when restarting a simulation race or replaying a video.

        Args:
            None.

        Returns:
            None.
        """
        self._pid.reset()
        self._hybrid.reset_derivative()
        self._speed.reset()
        self._fsm.reset()
        self._turn_memory.reset()
        self._nav_voter.reset()
        self._racing_line.reset()
        self._latency_comp.reset()
        self._prev_curvature = None
        self._last_speed_pct = settings.SPEED_PERCENT_MIN
        self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER
        self._prev_missed_time_sec = 0.0
        self._prev_drive_state = settings.DRIVE_STATE_NORMAL
        self._prev_control_tier = settings.CONTROL_TIER_DASHED_TRACK
        self._committed_turn_dir = 0
        self._turn_commit_frames = 0
        self._turn_clear_streak = 0
        self._commit_opposite_streak = 0
        self._straight_dropout_frames = 0
        self._was_calm_straight = False
        self._smooth_near_slope = None
        self._apex_hug_offset = 0.0
        self._smooth_far_slope = None
        self._straight_smooth_wheel = settings.WHEEL_PERCENT_CENTER
        self._straight_outlier_streak = 0
        self._in_straight_lock = False
        self._smooth_output_wheel = settings.WHEEL_PERCENT_CENTER
        self._live_lock_dir = 0
        self._live_lock_straight_streak = 0
        self._live_lock_opposite_streak = 0
        self._live_lock_inner_breach_streak = 0
        self._live_lock_blind_frames = 0
        self._live_kturn_frames = 0
        self._live_kturn_dir = 0
        self._live_wall_handoff_streak = 0

    def compute_command(
        self,
        vision: Optional[VisionResult],
        dt: float,
        manual_input: Optional[ManualInputState] = None,
        is_off_track: bool = False,
        off_track_side: float = 0.0,
        current_speed_mps: Optional[float] = None,
        frame_age_ms: float = 0.0,
    ) -> ControlCommand:
        """Compute the active ControlCommand with F1 4-phase racing line planning and full exception safety.

        input: vision (Optional[VisionResult]), dt (float), manual_input (Optional[ManualInputState]), is_off_track (bool), off_track_side (float), current_speed_mps (Optional[float]), frame_age_ms (float)
        output: finite, clamped ControlCommand with steering in [0.0, 100.0] and safe speed
        """
        if self._emergency_stopped:
            return ControlCommand(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.SPEED_PERCENT_MIN,
                mode=settings.MODE_STOPPED,
                emergency_stop=True,
                allow_reverse=False,
                drive_state=settings.MODE_STOPPED,
                corner_phase=settings.CORNER_PHASE_STRAIGHT,
            )

        if self._mode == settings.MODE_MANUAL:
            return self._compute_manual_command(manual_input)

        # AUTONOMOUS mode (no human in the loop)
        if vision is None:
            return ControlCommand(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.LOST_LANE_SPEED_PCT,
                mode=settings.MODE_AUTONOMOUS,
                emergency_stop=False,
                allow_reverse=False,
                drive_state=self._fsm.state,
                corner_phase=settings.CORNER_PHASE_STRAIGHT,
            )

        raw_dt = self._safe_finite_float(dt, settings.SIM_DT_SEC)
        if raw_dt <= 0.0:
            raw_dt = settings.SIM_DT_SEC
        safe_dt = max(settings.PID_MIN_DT_SEC, min(settings.PID_MAX_DT_SEC, raw_dt))

        raw_curv = self._safe_finite_float(vision.slope.curvature, 0.0)
        curv = max(-1.0, min(1.0, raw_curv))
        raw_near_slope = self._safe_finite_float(vision.near_slope, 0.0)
        raw_far_slope = self._safe_finite_float(vision.far_slope, 0.0)
        raw_e_near = max(-1.0, min(1.0, self._safe_finite_float(vision.e_near, 0.0)))
        raw_e_far = max(-1.0, min(1.0, self._safe_finite_float(vision.e_far, 0.0)))
        raw_cte_norm = max(-1.0, min(1.0, self._safe_finite_float(vision.cross_track_error, 0.0)))
        raw_cte_m = self._safe_finite_float(vision.slope.cross_track_error_m, 0.0)
        raw_bend = max(0.0, min(1.0, self._safe_finite_float(vision.bend_metric, 0.0)))
        raw_conf = max(0.0, min(1.0, self._safe_finite_float(vision.confidence, 0.0)))
        safe_off_track_side = self._safe_finite_float(off_track_side, 0.0)
        safe_age_ms = self._safe_finite_float(frame_age_ms, 0.0)
        has_corrupted_vision = (
            not self._is_finite_float(vision.slope.curvature)
            or not self._is_finite_float(vision.near_slope)
            or not self._is_finite_float(vision.far_slope)
            or not self._is_finite_float(vision.e_near)
            or not self._is_finite_float(vision.e_far)
        )

        slope_rate = (
            abs(curv - self._prev_curvature) / safe_dt
            if self._prev_curvature is not None
            else 0.0
        )
        self._prev_curvature = curv

        # Temporal EMA filtering on dash slopes prevents 1-frame spikes when bottom dash exits FOV
        ema_a = settings.SLOPE_EMA_ALPHA
        if (
            not has_corrupted_vision
            and vision.tracking.detected
            and len(vision.tracking.dashed_points) >= settings.MIN_POINTS_FOR_SLOPE
        ):
            if self._smooth_near_slope is None:
                self._smooth_near_slope = raw_near_slope
                self._smooth_far_slope = raw_far_slope
            else:
                self._smooth_near_slope = (
                    (1.0 - ema_a) * self._smooth_near_slope + ema_a * raw_near_slope
                )
                self._smooth_far_slope = (
                    (1.0 - ema_a) * self._smooth_far_slope + ema_a * raw_far_slope
                )
        elif self._smooth_near_slope is None:
            self._smooth_near_slope = raw_near_slope
            self._smooth_far_slope = raw_far_slope

        filt_near = self._safe_finite_float(self._smooth_near_slope, 0.0)
        filt_far = self._safe_finite_float(self._smooth_far_slope, 0.0)

        # Reset derivative memory on ANY driving-state transition or long dropout recovery
        state_changed = self._prev_drive_state != self._fsm.state
        recovered_from_dropout = (
            vision.tracking.detected
            and self._prev_missed_time_sec >= settings.DERIVATIVE_RESET_DROPOUT_SEC
        )
        if state_changed or recovered_from_dropout:
            self._pid.reset_derivative()
            self._hybrid.reset_derivative()

        # Estimate forward speed in m/s using active chassis profile (nonlinear real-car curve vs sim)
        est_speed_mps = (
            max(0.0, self._safe_finite_float(current_speed_mps, 0.0))
            if current_speed_mps is not None
            else max(0.0, self._chassis.speed_pct_to_mps(self._last_speed_pct))
        )

        # 0. Kinematic Latency Compensation: project pose forward across system_latency_ms
        comp_ground_pts, pred_pose = self._latency_comp.compensate_ground_points(
            ground_points=vision.slope.ground_points,
            fallback_wheel_pct=self._last_wheel_pct,
            fallback_speed_mps=est_speed_mps,
        )
        comp_near_slope = filt_near - pred_pose.yaw_rad
        comp_far_slope = filt_far - pred_pose.yaw_rad
        comp_delta = comp_far_slope - comp_near_slope
        raw_lane_w_m = self._safe_finite_float(vision.estimated_lane_width_m, 0.0)
        active_lane_w_m = (
            raw_lane_w_m
            if raw_lane_w_m > settings.EPSILON_SAFE_DIV
            else self._chassis.lane_width_m
        )
        half_lane_m = max(settings.EPSILON_SAFE_DIV, active_lane_w_m * 0.5)
        if self._latency_comp.latency_ms > 0.0:
            comp_cte_m = (
                float(comp_ground_pts[0][1])
                if comp_ground_pts
                else (raw_cte_m - pred_pose.y_lat_m)
            )
            lat_shift = pred_pose.y_lat_m / half_lane_m
            comp_lat_err = max(-1.0, min(1.0, raw_cte_norm - lat_shift))
            comp_near_err = max(-1.0, min(1.0, raw_e_near - lat_shift))
            comp_far_err = max(-1.0, min(1.0, raw_e_far - lat_shift))
        else:
            comp_cte_m = raw_cte_m
            comp_lat_err = raw_cte_norm
            comp_near_err = raw_e_near
            comp_far_err = raw_e_far

        # 1. Predictive Turn Memory Planner (queues upcoming turns strictly from genuine chained dashes)
        num_dashes = len(vision.tracking.dashed_points)
        chain_tip_x_norm = self._compute_chain_tip_x_norm(vision)
        tm_decision = self._turn_memory.update(
            detected=vision.tracking.detected and not vision.tracking.reconstructed_from_borders,
            num_dashes=num_dashes,
            near_slope=comp_near_slope,
            far_slope=comp_far_slope,
            bend_metric=raw_bend,
            lateral_error=raw_e_near,
            confidence=raw_conf,
            speed_mps=est_speed_mps,
            dt=safe_dt,
            chain_tip_x_norm=chain_tip_x_norm,
            far_lateral_error=raw_e_far,
        )
        upcoming_label = (
            tm_decision.upcoming_turn.direction_label
            if tm_decision.upcoming_turn is not None
            else ""
        )
        effective_bend = (
            max(raw_bend, tm_decision.upcoming_turn.sharpness)
            if (tm_decision.upcoming_turn is not None and tm_decision.executing)
            else raw_bend
        )

        # 1a. Multi-frame consensus Navigation Intent Voter (STRAIGHT / TURN_RIGHT / TURN_LEFT)
        queued_dir = (
            tm_decision.upcoming_turn.direction
            if tm_decision.upcoming_turn is not None
            else 0
        )
        in_recovery_pre = is_off_track or self._fsm.state in (
            settings.DRIVE_STATE_RECOVERY_REVERSE,
            settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
            settings.DRIVE_STATE_REACQUIRE,
        )
        if in_recovery_pre:
            self._nav_voter.reset()
            self._racing_line.reset()
            nav_decision = NavigationIntentDecision()
        else:
            nav_decision = self._nav_voter.update(
                vision=vision,
                near_slope=comp_near_slope,
                far_slope=comp_far_slope,
                tm_direction=tm_decision.active_direction,
                tm_executing=tm_decision.executing,
                queued_direction=queued_dir,
            )

        # 1a-2. Detect opposite-direction S-curve approaching while finishing the current corner
        cur_turn_dir = (
            nav_decision.direction
            if nav_decision.direction != 0
            else (
                self._committed_turn_dir
                if self._committed_turn_dir != 0
                else (
                    tm_decision.active_direction
                    if tm_decision.active_direction != 0
                    else (
                        1
                        if comp_near_slope >= settings.APEX_HUG_MIN_SLOPE_RAD
                        else (-1 if comp_near_slope <= -settings.APEX_HUG_MIN_SLOPE_RAD else 0)
                    )
                )
            )
        )
        s_curve_opposite_ahead = (
            cur_turn_dir != 0
            and (
                (comp_far_slope * float(-cur_turn_dir)) >= settings.S_CURVE_OPPOSITE_FAR_SLOPE_RAD
                or (raw_e_far * float(-cur_turn_dir)) >= settings.S_CURVE_OPPOSITE_FAR_ERR
            )
        )

        # 1b. F1 4-Phase Racing Line Planner (Outside-In -> Late Apex -> Exit / S-Curve Sacrifice)
        racing_plan = self._racing_line.update(
            near_slope=vision.near_slope if has_corrupted_vision else comp_near_slope,
            far_slope=vision.far_slope if has_corrupted_vision else comp_far_slope,
            curvature=vision.slope.curvature if has_corrupted_vision else curv,
            near_error=vision.e_near if has_corrupted_vision else comp_near_err,
            far_error=vision.e_far if has_corrupted_vision else comp_far_err,
            boundary_visible=vision.boundary_visible,
            left_border_x_norm=vision.boundary.left_border_x_norm,
            right_border_x_norm=vision.boundary.right_border_x_norm,
            lane_width_m=vision.estimated_lane_width_m,
            queued_dir=queued_dir,
            committed_turn_dir=(
                self._committed_turn_dir
                if self._committed_turn_dir != 0
                else (nav_decision.direction if nav_decision.committed else 0)
            ),
            last_wheel_pct=self._last_wheel_pct,
            is_live_rc=self._is_live_rc_source,
            latency_ms=self._latency_comp.latency_ms,
            frame_age_ms=safe_age_ms,
            dt=safe_dt,
            speed_mps=est_speed_mps,
        )
        apex_offset = racing_plan.lateral_offset
        self._apex_hug_offset = apex_offset
        apex_lat_err = max(-1.0, min(1.0, comp_lat_err + apex_offset))
        apex_near_err = max(-1.0, min(1.0, comp_near_err + apex_offset))
        apex_cte_m = comp_cte_m + apex_offset * half_lane_m
        hybrid_far_err = comp_far_err * racing_plan.early_efar_scale
        hybrid_far_slope = (
            comp_far_slope * racing_plan.early_efar_scale
            if racing_plan.early_efar_scale < 1.0
            else comp_far_slope
        )
        effective_s_curve_ahead = s_curve_opposite_ahead or racing_plan.s_curve_sacrifice_active

        # 2. Light integral/derivative trim via dt-normalized PID + Corridor-Aware Image-Space PD+FF Core
        pre_hybrid_turn_dir = (
            nav_decision.direction
            if (nav_decision.committed and nav_decision.direction != 0)
            else (
                self._committed_turn_dir
                if self._committed_turn_dir != 0
                else (tm_decision.active_direction if tm_decision.executing else 0)
            )
        )
        if effective_s_curve_ahead or racing_plan.phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE:
            pre_hybrid_turn_dir = 0
        corner_check_dir = (
            pre_hybrid_turn_dir
            if pre_hybrid_turn_dir != 0
            else (
                (1 if hybrid_far_err > 0.0 else -1)
                if abs(hybrid_far_err) >= settings.CORNER_ACTIVE_FAR_ERR_THRESHOLD
                else 0
            )
        )
        inner_wall_margin = self._compute_inner_wall_margin(vision, corner_check_dir)
        _, p_term, i_term, d_term, ff_term = self._pid.compute(
            lateral_error=apex_lat_err,
            curvature=curv,
            dt=safe_dt,
        )
        hybrid_ground_pts = (
            None
            if (self._is_live_rc_source and racing_plan.early_efar_scale <= 0.0)
            else comp_ground_pts
        )
        hybrid_out = self._hybrid.compute(
            near_slope=comp_near_slope,
            far_slope=hybrid_far_slope,
            curvature_delta=comp_delta,
            cross_track_error_m=apex_cte_m,
            speed_mps=est_speed_mps,
            ground_points=hybrid_ground_pts,
            pid_trim_pct=i_term + d_term,
            lateral_error=apex_lat_err,
            far_lateral_error=hybrid_far_err,
            latency_ms=self._latency_comp.latency_ms,
            dt=safe_dt,
            near_lateral_error=apex_near_err,
            active_turn_dir=pre_hybrid_turn_dir,
            inner_wall_margin=inner_wall_margin,
        )

        # 3. Preview-based adaptive longitudinal speed (Slow-In before turn-in + Fast-Out after unwind)
        steer_demand_ratio = min(
            1.0,
            max(
                abs(hybrid_out.wheel_pct - settings.WHEEL_PERCENT_CENTER),
                abs(self._last_wheel_pct - settings.WHEEL_PERCENT_CENTER),
            )
            / max(settings.EPSILON_SAFE_DIV, settings.WHEEL_PERCENT_CENTER),
        )
        in_recovery_now = self._fsm.state in (
            settings.DRIVE_STATE_RECOVERY_REVERSE,
            settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
            settings.DRIVE_STATE_REACQUIRE,
        )
        straight_wall_benign = (
            self._is_live_rc_source
            and vision.near_dashed_valid
            and num_dashes >= settings.STRAIGHT_HIGH_SPEED_MIN_DASHES
            and abs(raw_e_far) < settings.FRONT_WALL_STRAIGHT_IGNORE_FAR_ERR
            and vision.front_wall_distance_norm >= settings.FRONT_WALL_STRAIGHT_HARD_DIST_NORM
        )
        front_wall_close = (
            vision.boundary_visible
            and vision.front_wall_distance_norm < settings.FRONT_WALL_SLOWDOWN_DIST_NORM
            and not straight_wall_benign
        )
        is_sharp_approach = (
            racing_plan.phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
            and self._is_live_rc_source
        )
        sim_extreme_turn_queued = (
            (tm_decision.upcoming_turn is not None)
            and (
                self._is_live_rc_source
                or abs(curv) >= settings.RACING_LINE_SUB_RADIUS_HAIRPIN_CURV
            )
        )
        raw_speed_pct, speed_phase, speed_state = self._speed.compute_preview_speed(
            near_error=raw_e_near,
            far_error=raw_e_far,
            bend_metric=effective_bend,
            steering_ratio=steer_demand_ratio,
            confidence=raw_conf,
            dt=safe_dt,
            curvature=curv,
            lane_detected=vision.near_dashed_valid,
            using_turn_memory=vision.tracking.using_turn_memory or tm_decision.executing,
            slope_rate=slope_rate,
            near_slope=comp_near_slope,
            far_slope=comp_far_slope,
            curvature_delta=comp_delta,
            missed_time_sec=vision.missed_time_sec,
            in_recovery=in_recovery_now,
            num_dashes=num_dashes,
            turn_queued=(
                sim_extreme_turn_queued
                or front_wall_close
                or is_sharp_approach
            ),
            turn_executing=tm_decision.executing,
            s_curve_ahead=effective_s_curve_ahead,
            nav_committed=nav_decision.committed or (self._committed_turn_dir != 0),
            current_speed_mps=est_speed_mps,
            latency_ms=self._latency_comp.latency_ms,
            ground_points=comp_ground_pts,
            corner_type=racing_plan.corner_type,
        )
        if racing_plan.speed_cap_factor < 1.0 and vision.near_dashed_valid:
            max_str_cfg = (
                self._profile.real_max_straight_speed_pct
                if self._is_live_rc_source
                else self._profile.max_straight_speed_pct
            )
            min_crv_cfg = (
                self._profile.real_min_curve_speed_pct
                if self._is_live_rc_source
                else self._profile.min_curve_speed_pct
            )
            proactive_cap = max(min_crv_cfg, max_str_cfg * racing_plan.speed_cap_factor)
            raw_speed_pct = min(raw_speed_pct, proactive_cap)
        if racing_plan.suppress_exit_accel and vision.near_dashed_valid:
            corner_cap = (
                self._profile.real_max_safe_corner_speed_pct
                if self._is_live_rc_source
                else settings.MAX_SAFE_CORNER_SPEED_PCT
            )
            min_crv_cfg = (
                self._profile.real_min_curve_speed_pct
                if self._is_live_rc_source
                else self._profile.min_curve_speed_pct
            )
            if self._is_live_rc_source or racing_plan.s_curve_sacrifice_active:
                raw_speed_pct = min(raw_speed_pct, max(min_crv_cfg, corner_cap))
        if front_wall_close and vision.near_dashed_valid:
            corner_cap = (
                self._profile.real_max_safe_corner_speed_pct
                if self._is_live_rc_source
                else settings.MAX_SAFE_CORNER_SPEED_PCT
            )
            min_curve = (
                self._profile.real_min_curve_speed_pct
                if self._is_live_rc_source
                else self._profile.min_curve_speed_pct
            )
            raw_speed_pct = min(raw_speed_pct, max(min_curve, corner_cap))
        lat_scale = 1.0
        if self._latency_comp.latency_ms > 0.0:
            lat_units = self._latency_comp.latency_ms / settings.PERCENT_SCALE
            derate = (
                settings.REAL_LATENCY_SPEED_DERATE_PER_100MS
                if self._is_live_rc_source
                else settings.F1_SIM_LATENCY_DERATE_PER_100MS
            )
            lat_scale = max(
                settings.LATENCY_SPEED_MIN_SCALE,
                1.0 - derate * lat_units,
            )
            raw_speed_pct *= lat_scale

        # 4. Straight-Line Dropout Grace (2-3 brief blind frames on a straight hold calm damped wheel)
        in_straight_dropout_grace = False
        if vision.near_dashed_valid:
            self._straight_dropout_frames = 0
            self._was_calm_straight = (
                self._committed_turn_dir == 0
                and not tm_decision.executing
                and abs(comp_near_slope) <= settings.STRAIGHT_DROPOUT_MAX_SLOPE_RAD
                and abs(vision.cross_track_error) <= settings.STRAIGHT_LOCK_MAX_LAT_ERR
            )
        elif (
            self._was_calm_straight
            and self._committed_turn_dir == 0
            and not tm_decision.executing
            and tm_decision.upcoming_turn is None
            and not front_wall_close
            and (self._straight_dropout_frames + 1) <= settings.STRAIGHT_DROPOUT_GRACE_FRAMES
        ):
            self._straight_dropout_frames += 1
            in_straight_dropout_grace = True
        else:
            self._straight_dropout_frames += 1
            self._was_calm_straight = False

        # 5. Tier 2 BOUNDARY_GUIDED_TURN (remembered turn + solid border guardrail) vs Tier 1 DASHED_TRACK
        if in_straight_dropout_grace:
            boundary_turn_active = False
            tier2_dir = 0
            damped_offset = (
                (self._last_wheel_pct - settings.WHEEL_PERCENT_CENTER)
                * settings.STRAIGHT_DROPOUT_DAMPING_FACTOR
            )
            base_wheel = max(
                settings.WHEEL_PERCENT_MIN,
                min(settings.WHEEL_PERCENT_MAX, settings.WHEEL_PERCENT_CENTER + damped_offset),
            )
            raw_speed_pct = max(raw_speed_pct, self._profile.min_curve_speed_pct)
        else:
            boundary_turn_active, tier2_wheel, tier2_speed, tier2_dir = (
                self._compute_boundary_guided_turn(
                    vision=vision,
                    tm_executing=tm_decision.executing,
                    tm_direction=tm_decision.active_direction,
                    tm_wheel_override=tm_decision.wheel_override_pct,
                    tm_speed_factor=tm_decision.speed_cap_factor,
                    base_speed_pct=raw_speed_pct,
                    nav_decision=nav_decision,
                )
            )
            base_wheel = tier2_wheel if boundary_turn_active else hybrid_out.wheel_pct
            if boundary_turn_active:
                raw_speed_pct = tier2_speed

        if boundary_turn_active and (
            (tier2_dir > 0 and self._committed_turn_dir < 0)
            or (tier2_dir < 0 and self._committed_turn_dir > 0)
        ):
            # Wall-collision / inside-cut guard overrode stale turn commitment -> release old latch
            self._committed_turn_dir = 0
            self._turn_commit_frames = 0
            self._turn_clear_streak = 0

        corridor_centered = (
            boundary_turn_active
            and vision.boundary_visible
            and vision.boundary.left_border_x_norm is not None
            and vision.boundary.right_border_x_norm is not None
            and vision.front_wall_distance_norm >= settings.FRONT_WALL_TURN_DIST_NORM
        )
        prev_committed_turn_dir = self._committed_turn_dir
        raw_wheel_pct, raw_speed_pct, commit_holding, effective_lane_side = (
            self._apply_turn_commitment(
                vision=vision,
                wheel_pct=base_wheel,
                speed_pct=raw_speed_pct,
                near_slope=comp_near_slope,
                far_slope=comp_far_slope,
                corridor_centered=corridor_centered,
            )
        )
        if tier2_dir != 0 and effective_lane_side == 0.0:
            effective_lane_side = float(tier2_dir)
        elif tm_decision.active_direction != 0 and effective_lane_side == 0.0:
            effective_lane_side = float(tm_decision.active_direction)

        # Full 100% steering lock inside sharp corners & chained back-to-back turns on live RC hardware:
        # Speed x Latency predictive early turn-in lead shifts corner entry earlier by v * latency_sec
        # so 80%+ speed with ~0.20s delay initiates rotation BEFORE reaching the outer wall!
        hairpin_full_lock_active = False
        live_lead_norm = 0.0
        if (
            self._is_live_rc_source
            and est_speed_mps > settings.LIVE_LATENCY_LEAD_MIN_SPEED_MPS
            and self._latency_comp.latency_ms > 0.0
        ):
            v_span = max(
                settings.EPSILON_SAFE_DIV,
                settings.LIVE_LATENCY_LEAD_MAX_SPEED_MPS - settings.LIVE_LATENCY_LEAD_MIN_SPEED_MPS,
            )
            v_frac = min(1.0, (est_speed_mps - settings.LIVE_LATENCY_LEAD_MIN_SPEED_MPS) / v_span)
            lat_frac = min(
                1.2,
                self._latency_comp.latency_ms
                / max(settings.EPSILON_SAFE_DIV, settings.LIVE_LATENCY_LEAD_REF_MS),
            )
            live_lead_norm = min(1.0, v_frac * lat_frac)
        eff_wide_turn_in_far_err = (
            settings.LIVE_WIDE_IN_TURN_IN_FAR_ERR
            - live_lead_norm * settings.LIVE_LATENCY_EARLY_TURN_IN_EF_SHIFT
        )
        eff_lock_far_err = (
            settings.LIVE_FULL_LOCK_ENTRY_FAR_ERR
            - live_lead_norm * settings.LIVE_LATENCY_EARLY_LOCK_EF_SHIFT
        )
        eff_lock_bend_delta = (
            settings.LIVE_FULL_LOCK_MIN_BEND_DELTA
            - live_lead_norm * settings.LIVE_LATENCY_EARLY_LOCK_BEND_SHIFT
        )
        wide_in_completed = (
            racing_plan.turn_direction != 0
            and (raw_e_near * float(racing_plan.turn_direction))
            >= settings.LIVE_WIDE_IN_COMPLETED_OUTSIDE_ERR
        )
        wide_in_wall_urgent = (
            vision.boundary_visible
            and vision.front_wall_distance_norm <= settings.LIVE_WIDE_IN_MIN_FRONT_WALL_DIST
        )
        live_wide_in_setup = (
            self._is_live_rc_source
            and self._live_lock_dir == 0
            and racing_plan.phase == settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
            and not wide_in_completed
            and abs(comp_near_slope) < settings.LIVE_WIDE_IN_MAX_APPROACH_NEAR_SLOPE_RAD
            and abs(comp_far_err) < eff_wide_turn_in_far_err
            and abs(raw_e_far) < eff_wide_turn_in_far_err
            and abs(curv) < settings.SHARP_HAIRPIN_FULL_LOCK_CURVATURE
            and not wide_in_wall_urgent
            and not boundary_turn_active
        )
        if live_wide_in_setup:
            # During Live-RC Wide-In setup, let the outside-shifted hybrid controller steer physically to the outside!
            raw_wheel_pct = hybrid_out.wheel_pct
            commit_holding = False
        far_bend_mag = max(abs(comp_far_err - comp_near_err), abs(raw_e_far - raw_e_near))
        raw_near_slp_val = (
            float(vision.slope.near_slope)
            if math.isfinite(vision.slope.near_slope)
            else 0.0
        )
        raw_near_slp_mag = abs(raw_near_slp_val)
        raw_far_slp_mag = (
            abs(float(vision.slope.far_slope))
            if math.isfinite(vision.slope.far_slope)
            else 0.0
        )
        urgent_far_sharp_turn = (
            abs(raw_e_far) >= settings.LIVE_URGENT_FAR_TURN_IN_ERR
            and far_bend_mag >= settings.LIVE_URGENT_FAR_TURN_IN_BEND
            and raw_far_slp_mag >= settings.LIVE_URGENT_FAR_TURN_IN_SLOPE_RAD
            and vision.near_dashed_valid
        )
        live_sharp_committed = (
            self._is_live_rc_source
            and not live_wide_in_setup
            and (
                (
                    (nav_decision.committed or self._committed_turn_dir != 0)
                    and (
                        max(abs(comp_near_slope), raw_near_slp_mag) >= settings.LIVE_FULL_LOCK_ENTRY_SLOPE_RAD
                        or (
                            max(abs(comp_far_err), abs(raw_e_far)) >= eff_lock_far_err
                            and far_bend_mag >= eff_lock_bend_delta
                        )
                        or abs(curv) >= settings.SHARP_HAIRPIN_FULL_LOCK_CURVATURE
                    )
                )
                or urgent_far_sharp_turn
            )
        )
        if (
            self._is_live_rc_source
            and not live_wide_in_setup
            and not boundary_turn_active
            and not in_straight_dropout_grace
            and not corridor_centered
            and not s_curve_opposite_ahead
            and (
                live_sharp_committed
                or abs(curv) >= settings.SHARP_HAIRPIN_FULL_LOCK_CURVATURE
                or abs(comp_near_slope) >= settings.SHARP_HAIRPIN_FULL_LOCK_SLOPE_RAD
            )
        ):
            # Consensus turn direction: NEVER let latency yaw subtraction invert a committed corner into wrong-way lock!
            raw_far_sign = 1 if raw_e_far > 0.0 else (-1 if raw_e_far < 0.0 else 0)
            raw_near_sign = (
                (1 if raw_near_slp_val > 0.0 else -1)
                if raw_near_slp_mag >= settings.STRAIGHT_SLOPE_DEADBAND_RAD
                else 0
            )
            if nav_decision.committed and nav_decision.direction != 0:
                hairpin_dir = nav_decision.direction
            elif self._committed_turn_dir != 0:
                hairpin_dir = self._committed_turn_dir
            elif abs(raw_e_far) >= eff_lock_far_err and raw_far_sign != 0:
                hairpin_dir = raw_far_sign
            elif raw_near_sign != 0:
                hairpin_dir = raw_near_sign
            elif abs(comp_near_slope) >= settings.STRAIGHT_SLOPE_DEADBAND_RAD:
                hairpin_dir = 1 if comp_near_slope > 0.0 else -1
            else:
                hairpin_dir = nav_decision.direction
            if hairpin_dir != 0:
                left_b = vision.boundary.left_border_x_norm
                right_b = vision.boundary.right_border_x_norm
                both_ordered = (
                    left_b is not None
                    and right_b is not None
                    and left_b < 0.0 < right_b
                )
                inner_too_close = both_ordered and vision.boundary_visible and (
                    (hairpin_dir > 0 and right_b < settings.NAV_COMMIT_WALL_ESCAPE_MARGIN)
                    or (hairpin_dir < 0 and (-left_b) < settings.NAV_COMMIT_WALL_ESCAPE_MARGIN)
                )
                inside_overshot = (vision.e_near * float(hairpin_dir)) <= -settings.CORNER_INSIDE_SAFE_EN_MAX
                if not inner_too_close and not inside_overshot:
                    raw_wheel_pct = (
                        settings.WHEEL_PERCENT_MAX
                        if hairpin_dir > 0
                        else settings.WHEEL_PERCENT_MIN
                    )
                    raw_speed_pct = min(raw_speed_pct, self._profile.real_max_safe_corner_speed_pct)
                    hairpin_full_lock_active = True

        # Continuous Live-RC Full-Lock Hold across back-to-back corners + sub-radius micro K-turn escape:
        live_kturn_active = False
        live_kturn_wheel = settings.WHEEL_PERCENT_CENTER
        live_kturn_speed = settings.SPEED_PERCENT_MIN
        live_lock_holding = False
        if self._is_live_rc_source and not in_recovery_now and not is_off_track:
            if self._live_kturn_frames > 0 and self._live_kturn_dir != 0:
                self._live_kturn_frames -= 1
                live_kturn_active = True
                # Opposite steering while reversing pivots the nose deeper into the corner!
                live_kturn_wheel = (
                    settings.WHEEL_PERCENT_MIN
                    if self._live_kturn_dir > 0
                    else settings.WHEEL_PERCENT_MAX
                )
                live_kturn_speed = settings.LIVE_LOCK_WALL_KTURN_REVERSE_SPEED_PCT
                raw_wheel_pct = live_kturn_wheel
                raw_speed_pct = live_kturn_speed
                hairpin_full_lock_active = True
                live_lock_holding = True
                if self._live_kturn_frames == 0:
                    self._live_lock_blind_frames = 0
            else:
                raw_wheel_pct, raw_speed_pct, live_lock_holding = self._update_live_full_lock_hold(
                    vision=vision,
                    num_dashes=num_dashes,
                    comp_near_slope=comp_near_slope,
                    comp_far_slope=comp_far_slope,
                    comp_far_err=comp_far_err,
                    hairpin_full_lock_active=hairpin_full_lock_active,
                    boundary_turn_active=boundary_turn_active,
                    corridor_centered=corridor_centered,
                    tier2_dir=tier2_dir,
                    nav_decision=nav_decision,
                    raw_wheel_pct=raw_wheel_pct,
                    raw_speed_pct=raw_speed_pct,
                )
                if live_lock_holding:
                    hairpin_full_lock_active = True
        else:
            self._live_lock_dir = 0
            self._live_lock_straight_streak = 0
            self._live_lock_opposite_streak = 0
            self._live_lock_blind_frames = 0
            self._live_kturn_frames = 0
            self._live_kturn_dir = 0

        # Tier 1 Straight-Line Anti-Drift Lock + 2-frame outlier confirmation (zero lag on turns)
        holding_turn = commit_holding or tm_decision.executing or boundary_turn_active or hairpin_full_lock_active
        is_sharp_corner = holding_turn or (
            abs(comp_near_slope) >= settings.FULL_LOCK_SHARP_SLOPE_RAD
        )
        is_calm_straight = (
            vision.near_dashed_valid
            and not is_sharp_corner
            and self._committed_turn_dir == 0
            and abs(comp_near_slope) <= settings.STRAIGHT_LOCK_MAX_SLOPE_RAD
            and abs(vision.cross_track_error) <= settings.STRAIGHT_LOCK_MAX_LAT_ERR
        )
        if is_calm_straight:
            self._in_straight_lock = True
            self._straight_outlier_streak = 0
            # Unwind briskly when returning from a sharp turn; apply calm 0.20 lock once near center
            a_str = (
                settings.STRAIGHT_LOCK_EMA_ALPHA
                if abs(self._straight_smooth_wheel - settings.WHEEL_PERCENT_CENTER)
                <= settings.STRAIGHT_LOCK_ENGAGE_DEV_PCT
                else settings.STEER_OUTPUT_EMA_ALPHA
            )
            self._straight_smooth_wheel = (
                (1.0 - a_str) * self._straight_smooth_wheel + a_str * raw_wheel_pct
            )
            if (
                abs(self._straight_smooth_wheel - settings.WHEEL_PERCENT_CENTER)
                <= settings.STRAIGHT_CENTER_SNAP_PCT
                and abs(comp_far_err) < settings.CORNER_ACTIVE_FAR_ERR_THRESHOLD
            ):
                self._straight_smooth_wheel = settings.WHEEL_PERCENT_CENTER
            raw_wheel_pct = self._straight_smooth_wheel
        elif (
            self._in_straight_lock
            and not is_sharp_corner
            and abs(comp_near_slope) < settings.TURN_COMMIT_SLOPE_RAD
            and (self._straight_outlier_streak + 1) < settings.STRAIGHT_OUTLIER_CONFIRM_FRAMES
        ):
            # Single isolated noisy frame cannot break a calm straight lock
            self._straight_outlier_streak += 1
            raw_wheel_pct = self._straight_smooth_wheel
        else:
            self._in_straight_lock = False
            self._straight_outlier_streak = 0
            self._straight_smooth_wheel = raw_wheel_pct

        # Multi-frame consensus Straight spike protection + Committed-Turn anti-reversal guard
        # (Skip anti-reversal clamp if Priority-2 boundary wall guard explicitly overrode direction to avoid a close wall)
        wall_overrode_nav = (
            boundary_turn_active
            and tier2_dir != 0
            and nav_decision.direction != 0
            and tier2_dir != nav_decision.direction
        )
        if (
            nav_decision.committed
            and nav_decision.direction != 0
            and not wall_overrode_nav
            and not live_lock_holding
            and not in_recovery_now
            and not is_off_track
        ):
            raw_wheel_pct = self._nav_voter.apply_anti_reversal_clamp(
                wheel_pct=raw_wheel_pct,
                decision=nav_decision,
                vision=vision,
            )
        elif (
            nav_decision.intent == settings.NAV_INTENT_STRAIGHT
            and not is_sharp_corner
            and not front_wall_close
            and not in_recovery_now
            and not is_off_track
            and abs(comp_near_slope) < settings.TURN_COMMIT_SLOPE_RAD
            and (
                num_dashes < settings.MIN_POINTS_FOR_SLOPE
                or abs(vision.cross_track_error) <= settings.STRAIGHT_LOCK_MAX_LAT_ERR
            )
            and abs(raw_wheel_pct - self._last_wheel_pct) > settings.NAV_STRAIGHT_MAX_SINGLE_JUMP_PCT
        ):
            # Damp isolated 1-2 frame lateral spikes while multi-frame consensus confirms STRAIGHT
            alpha_sp = settings.NAV_STRAIGHT_SPIKE_DAMP_ALPHA
            raw_wheel_pct = (1.0 - alpha_sp) * self._last_wheel_pct + alpha_sp * raw_wheel_pct

        # Monotonic curvature-proportional turn steering floor: inside an active committed turn with safe
        # inner-border margin, NEVER allow wheel to relax back to 50% or counter-steer mid-arc!
        # Never let a far-side boundary turn override an active _live_lock_dir in the opposite direction.
        floor_turn_dir = (
            self._live_lock_dir
            if (live_lock_holding and self._live_lock_dir != 0)
            else (
                tier2_dir
                if (boundary_turn_active and not corridor_centered and tier2_dir != 0)
                else (
                    nav_decision.direction
                    if (nav_decision.committed and nav_decision.direction != 0 and not wall_overrode_nav)
                    else (self._committed_turn_dir if self._committed_turn_dir != 0 else 0)
                )
            )
        )
        floor_inner_margin = self._compute_inner_wall_margin(vision, floor_turn_dir)
        floor_wall_safe = (
            floor_inner_margin is None
            or floor_inner_margin > settings.CORNER_INNER_WALL_SAFETY_MARGIN
        )
        floor_inside_en_mag = (
            max(0.0, -(comp_near_err * float(floor_turn_dir)))
            if (floor_turn_dir != 0 and vision.near_dashed_valid)
            else 0.0
        )
        if floor_inside_en_mag <= settings.CORNER_INSIDE_RAMP_START_EN:
            floor_corridor_scale = 1.0
        elif floor_inside_en_mag >= settings.CORNER_INSIDE_SAFE_EN_MAX:
            floor_corridor_scale = 0.0
        else:
            floor_span = max(
                settings.EPSILON_SAFE_DIV,
                settings.CORNER_INSIDE_SAFE_EN_MAX - settings.CORNER_INSIDE_RAMP_START_EN,
            )
            floor_corridor_scale = 1.0 - (
                (floor_inside_en_mag - settings.CORNER_INSIDE_RAMP_START_EN) / floor_span
            )
        floor_inner_safe = floor_wall_safe and floor_corridor_scale > 0.0
        floor_bend_delta = (comp_far_err - comp_near_err) * float(floor_turn_dir) if floor_turn_dir != 0 else 0.0
        floor_curve_active = (
            boundary_turn_active
            or (comp_far_err * float(floor_turn_dir)) >= settings.CORNER_ACTIVE_FAR_ERR_THRESHOLD
            or (
                floor_bend_delta >= settings.CORNER_ACTIVE_BEND_DELTA
                and (comp_far_slope * float(floor_turn_dir)) >= settings.CORNER_ACTIVE_SLOPE_THRESHOLD_RAD
            )
        )
        floor_source_scale = 1.0 if self._is_live_rc_source else settings.SIM_TURN_FLOOR_SCALE
        if (
            floor_turn_dir != 0
            and floor_inner_safe
            and not effective_s_curve_ahead
            and racing_plan.phase != settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
            and not wall_overrode_nav
            and not in_recovery_now
            and not is_off_track
            and floor_curve_active
        ):
            ef_mag = max(0.0, comp_far_err * float(floor_turn_dir))
            floor_offset = (
                min(
                    settings.TURN_FLOOR_MAX_OFFSET_PCT,
                    settings.TURN_FLOOR_BASE_OFFSET_PCT
                    + settings.TURN_FLOOR_EF_GAIN_PCT * ef_mag,
                )
                * floor_corridor_scale
                * floor_source_scale
            )
            if floor_turn_dir > 0:
                raw_wheel_pct = max(
                    raw_wheel_pct,
                    settings.WHEEL_PERCENT_CENTER + floor_offset,
                )
            else:
                raw_wheel_pct = min(
                    raw_wheel_pct,
                    settings.WHEEL_PERCENT_CENTER - floor_offset,
                )

        # 5. Adaptive steering authority, anti-oscillation & Tier 3 K-TURN REVERSE RECOVERY
        active_turn_dir = (
            tier2_dir
            if boundary_turn_active and tier2_dir != 0
            else (
                self._committed_turn_dir
                if self._committed_turn_dir != 0
                else (
                    tm_decision.active_direction
                    if tm_decision.active_direction != 0
                    else nav_decision.direction
                )
            )
        )
        effective_near = (
            float(active_turn_dir) * settings.TURN_COMMIT_SLOPE_RAD
            if holding_turn and active_turn_dir != 0
            else comp_near_slope
        )
        road_surface_visible = (
            vision.road_surface_ratio >= settings.ROAD_SURFACE_MIN_RECOVERY_RATIO
            or vision.near_dashed_valid
            or vision.boundary_visible
        )
        in_committed_turn = bool(
            nav_decision.committed
            or self._committed_turn_dir != 0
            or boundary_turn_active
            or tm_decision.executing
            or hairpin_full_lock_active
        )
        fsm_out = self._fsm.step(
            raw_wheel_pct=raw_wheel_pct,
            raw_speed_pct=raw_speed_pct,
            lateral_error=raw_cte_norm,
            lane_detected=vision.near_dashed_valid or in_straight_dropout_grace,
            using_turn_memory=vision.tracking.using_turn_memory or holding_turn,
            near_border_proximity=vision.tracking.near_border_proximity,
            last_known_lane_side=effective_lane_side,
            is_off_track=is_off_track,
            off_track_side=safe_off_track_side,
            near_slope=effective_near,
            far_slope=comp_far_slope,
            curvature=curv,
            num_dashes=num_dashes,
            bypass_slew=is_sharp_corner,
            boundary_visible=vision.boundary_visible,
            dt=safe_dt,
            active_turn_dir=active_turn_dir,
            road_surface_visible=road_surface_visible,
            is_live_rc=self._is_live_rc_source,
            in_committed_turn=in_committed_turn,
        )

        # Responsive low-pass steering smoother kills frame-to-frame micro-jitter while preserving instant urgent lock
        urgent_boundary_wall = (
            boundary_turn_active
            and (
                self._is_live_rc_source
                or vision.front_wall_distance_norm <= settings.FRONT_WALL_FULL_LOCK_DIST_NORM
                or vision.boundary_margin <= settings.BOUNDARY_TURN_FULL_LOCK_MARGIN
            )
            and (
                fsm_out.wheel_pct <= settings.WHEEL_PERCENT_MIN + settings.EPSILON_SAFE_DIV
                or fsm_out.wheel_pct >= settings.WHEEL_PERCENT_MAX - settings.EPSILON_SAFE_DIV
            )
        )
        fresh_sharp_latch = (
            prev_committed_turn_dir == 0
            and self._committed_turn_dir != 0
            and abs(comp_near_slope) >= settings.TURN_COMMIT_SLOPE_RAD
        )
        is_urgent_full_lock = (
            hairpin_full_lock_active
            or tm_decision.executing
            or fresh_sharp_latch
            or abs(comp_near_slope) >= settings.FULL_LOCK_SHARP_SLOPE_RAD
            or fsm_out.allow_reverse
            or fsm_out.drive_state != settings.DRIVE_STATE_NORMAL
            or urgent_boundary_wall
        )
        if is_urgent_full_lock:
            final_wheel_pct = fsm_out.wheel_pct
            self._smooth_output_wheel = final_wheel_pct
        else:
            base_out_alpha = (
                settings.STEER_OUTPUT_CORNER_ALPHA
                if in_committed_turn
                else settings.STEER_OUTPUT_EMA_ALPHA
            )
            latency_alpha_boost = (
                (self._latency_comp.latency_ms / settings.PERCENT_SCALE)
                * settings.STEER_OUTPUT_LATENCY_ALPHA_BOOST_PER_100MS
            )
            speed_alpha_boost = (
                max(0.0, est_speed_mps - settings.F1_SIM_STEER_SCHED_REF_MPS)
                * settings.F1_SIM_STEER_EMA_SPEED_BOOST_PER_MPS
                if not self._is_live_rc_source
                else 0.0
            )
            out_alpha = min(1.0, base_out_alpha + latency_alpha_boost + speed_alpha_boost)
            self._smooth_output_wheel = (
                (1.0 - out_alpha) * self._smooth_output_wheel
                + out_alpha * fsm_out.wheel_pct
            )
            final_wheel_pct = max(
                settings.WHEEL_PERCENT_MIN,
                min(settings.WHEEL_PERCENT_MAX, self._smooth_output_wheel),
            )
            # Enforce smooth monotonic floor only when already on the turning side to prevent mid-turn relaxation
            if (
                floor_turn_dir != 0
                and floor_inner_safe
                and not effective_s_curve_ahead
                and racing_plan.phase != settings.RACING_LINE_PHASE_APPROACH_OUTSIDE
                and not wall_overrode_nav
                and floor_curve_active
            ):
                ef_mag = max(0.0, comp_far_err * float(floor_turn_dir))
                min_hold = (
                    settings.BOUNDARY_TURN_MIN_OFFSET_PCT
                    if boundary_turn_active
                    else (
                        min(
                            settings.TURN_FLOOR_MAX_OFFSET_PCT,
                            settings.TURN_FLOOR_BASE_OFFSET_PCT
                            + settings.TURN_FLOOR_EF_GAIN_PCT * ef_mag,
                        )
                        * floor_corridor_scale
                        * floor_source_scale
                    )
                )
                if floor_turn_dir > 0 and final_wheel_pct >= settings.WHEEL_PERCENT_CENTER:
                    final_wheel_pct = max(final_wheel_pct, settings.WHEEL_PERCENT_CENTER + min_hold)
                elif floor_turn_dir < 0 and final_wheel_pct <= settings.WHEEL_PERCENT_CENTER:
                    final_wheel_pct = min(final_wheel_pct, settings.WHEEL_PERCENT_CENTER - min_hold)
                self._smooth_output_wheel = final_wheel_pct

        # Micro K-turn wall-escape override (0.27s counter-steered reverse to pivot nose into sub-radius hairpin)
        if live_kturn_active:
            self._last_wheel_pct = live_kturn_wheel
            self._last_speed_pct = 0.0
            self._smooth_output_wheel = live_kturn_wheel
            self._prev_missed_time_sec = vision.missed_time_sec
            self._prev_drive_state = settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE
            self._latency_comp.record_command(
                wheel_pct=live_kturn_wheel,
                speed_pct=live_kturn_speed,
                dt=safe_dt,
            )
            return ControlCommand(
                wheel_pct=live_kturn_wheel,
                speed_pct=live_kturn_speed,
                mode=settings.MODE_AUTONOMOUS,
                emergency_stop=False,
                allow_reverse=True,
                p_term=p_term,
                i_term=i_term,
                d_term=d_term,
                ff_term=ff_term,
                drive_state=settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
                corner_phase=settings.CORNER_PHASE_REVERSE_RECOVERY,
                speed_state=settings.SPEED_STATE_RECOVERY,
                upcoming_turn_label=upcoming_label,
                turn_memory_active=True,
                control_tier=settings.CONTROL_TIER_REVERSE_COUNTER,
                nav_intent=nav_decision.intent,
                nav_committed=nav_decision.committed,
                nav_confidence=nav_decision.confidence,
            )

        final_wheel_pct = max(
            settings.WHEEL_PERCENT_MIN,
            min(
                settings.WHEEL_PERCENT_MAX,
                self._safe_finite_float(final_wheel_pct, settings.WHEEL_PERCENT_CENTER),
            ),
        )
        safe_out_speed = self._safe_finite_float(fsm_out.speed_pct, settings.SPEED_PERCENT_MIN)
        # Compensate physical foam-mat front-tire scrub at full steering lock on Live RC
        # (strictly bounded by real_max_safe_corner_speed_pct so grip safety cap is never violated!)
        if (
            self._is_live_rc_source
            and not fsm_out.allow_reverse
            and fsm_out.drive_state == settings.DRIVE_STATE_NORMAL
            and safe_out_speed > 0.0
            and abs(final_wheel_pct - settings.WHEEL_PERCENT_CENTER)
            >= settings.REAL_FULL_LOCK_SCRUB_WHEEL_DEV_MIN_PCT
        ):
            safe_out_speed = min(
                self._profile.real_max_safe_corner_speed_pct,
                safe_out_speed + settings.REAL_FULL_LOCK_SCRUB_BOOST_PCT,
            )
        self._last_speed_pct = max(0.0, safe_out_speed)
        self._last_wheel_pct = final_wheel_pct
        self._prev_missed_time_sec = vision.missed_time_sec
        self._prev_drive_state = fsm_out.drive_state
        self._latency_comp.record_command(
            wheel_pct=final_wheel_pct,
            speed_pct=safe_out_speed if not fsm_out.allow_reverse else fsm_out.speed_pct,
            dt=safe_dt,
        )

        if fsm_out.drive_state == settings.DRIVE_STATE_SAFE_STOP:
            return ControlCommand(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.SPEED_PERCENT_MIN,
                mode=settings.MODE_STOPPED,
                emergency_stop=False,
                allow_reverse=False,
                p_term=p_term,
                i_term=i_term,
                d_term=d_term,
                ff_term=ff_term,
                drive_state=settings.DRIVE_STATE_SAFE_STOP,
                corner_phase=settings.CORNER_PHASE_STRAIGHT,
                speed_state=settings.SPEED_STATE_RECOVERY,
                upcoming_turn_label=upcoming_label,
                turn_memory_active=False,
                control_tier=settings.CONTROL_TIER_REVERSE_COUNTER,
                nav_intent=nav_decision.intent,
                nav_committed=False,
                nav_confidence=nav_decision.confidence,
            )

        is_reverse_tier = fsm_out.drive_state in (
            settings.DRIVE_STATE_RECOVERY_REVERSE,
            settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
        )
        if is_reverse_tier:
            control_tier = settings.CONTROL_TIER_REVERSE_COUNTER
        elif boundary_turn_active:
            control_tier = settings.CONTROL_TIER_BOUNDARY_TURN
        else:
            control_tier = settings.CONTROL_TIER_DASHED_TRACK

        if control_tier != self._prev_control_tier:
            self._pid.reset_derivative()
            self._hybrid.reset_derivative()
            self._prev_control_tier = control_tier

        active_phase = (
            settings.CORNER_PHASE_REVERSE_RECOVERY
            if is_reverse_tier
            else speed_phase
        )
        active_speed_state = (
            settings.SPEED_STATE_RECOVERY
            if fsm_out.drive_state
            in (
                settings.DRIVE_STATE_RECOVERY_REVERSE,
                settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
                settings.DRIVE_STATE_REACQUIRE,
            )
            else speed_state
        )

        out_speed_cmd = safe_out_speed if not fsm_out.allow_reverse else fsm_out.speed_pct
        return ControlCommand(
            wheel_pct=final_wheel_pct,
            speed_pct=out_speed_cmd,
            mode=settings.MODE_AUTONOMOUS,
            emergency_stop=False,
            allow_reverse=fsm_out.allow_reverse,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            ff_term=ff_term,
            drive_state=fsm_out.drive_state,
            corner_phase=active_phase,
            speed_state=active_speed_state,
            upcoming_turn_label=upcoming_label,
            turn_memory_active=tm_decision.executing or boundary_turn_active,
            control_tier=control_tier,
            nav_intent=nav_decision.intent,
            nav_committed=nav_decision.committed,
            nav_confidence=nav_decision.confidence,
        )

    def _compute_boundary_guided_turn(
        self,
        vision: VisionResult,
        tm_executing: bool,
        tm_direction: int,
        tm_wheel_override: Optional[float],
        tm_speed_factor: float,
        base_speed_pct: float,
        nav_decision: Optional[NavigationIntentDecision] = None,
    ) -> tuple[bool, float, float, int]:
        """Execute Priority-2 solid-border wall follow when no valid dashes exist in the Near-PID zone.

        input: vision (VisionResult), tm_executing (bool), tm_direction (int), tm_wheel_override (Optional[float]), tm_speed_factor (float), base_speed_pct (float), nav_decision (Optional[NavigationIntentDecision])
        output: tuple of (active, wheel_pct, speed_pct, turn_direction)
        """
        # Priority 1 strictly owns control whenever a verified near-zone dash exists (unless Turn Memory is executing);
        # NavigationIntentVoter enforces >= 2 dashes for directional votes and anti-reversal clamping on isolated blobs.
        real_dash_count = (
            len(vision.tracking.dashed_points)
            if (vision.near_dashed_valid and not vision.tracking.reconstructed_from_borders)
            else 0
        )
        if vision.near_dashed_valid and not tm_executing:
            return (False, settings.WHEEL_PERCENT_CENTER, base_speed_pct, 0)

        min_curve_cfg = (
            self._profile.real_min_curve_speed_pct
            if self._is_live_rc_source
            else self._profile.min_curve_speed_pct
        )
        corner_cap_cfg = (
            self._profile.real_max_safe_corner_speed_pct
            if self._is_live_rc_source
            else settings.MAX_SAFE_CORNER_SPEED_PCT
        )
        floor_spd = min(
            corner_cap_cfg,
            min_curve_cfg
            * min(tm_speed_factor, settings.BOUNDARY_TURN_SPEED_FACTOR),
        )
        safe_spd = min(
            corner_cap_cfg,
            max(base_speed_pct, floor_spd),
        )

        # Case 2A: Both LEFT and RIGHT solid borders visible with clear road ahead -> corridor centering
        # (NEVER let corridor-midpoint steer opposite to an active committed turn when inner wall is safe!)
        left_x = vision.boundary.left_border_x_norm
        right_x = vision.boundary.right_border_x_norm
        front_dist = vision.front_wall_distance_norm
        active_commit_dir = (
            tm_direction
            if tm_direction != 0
            else (
                self._committed_turn_dir
                if self._committed_turn_dir != 0
                else (
                    nav_decision.direction
                    if (nav_decision is not None and nav_decision.committed and nav_decision.direction != 0)
                    else 0
                )
            )
        )
        if (
            vision.boundary_visible
            and left_x is not None
            and right_x is not None
            and left_x <= -settings.DASH_BORDER_RECON_STRADDLE_MIN_NORM
            and right_x >= settings.DASH_BORDER_RECON_STRADDLE_MIN_NORM
            and front_dist >= settings.FRONT_WALL_TURN_DIST_NORM
        ):
            corridor_mid = 0.5 * (left_x + right_x)
            mid_dir = 1 if corridor_mid > 0.0 else (-1 if corridor_mid < 0.0 else 0)
            inner_safe_for_commit = (
                active_commit_dir == 0
                or (active_commit_dir > 0 and right_x >= settings.CORNER_INNER_WALL_SAFETY_MARGIN)
                or (active_commit_dir < 0 and (-left_x) >= settings.CORNER_INNER_WALL_SAFETY_MARGIN)
            )
            if (
                not self._is_live_rc_source
                or active_commit_dir == 0
                or not inner_safe_for_commit
                or mid_dir == active_commit_dir
            ):
                center_wheel = max(
                    settings.WHEEL_PERCENT_MIN,
                    min(
                        settings.WHEEL_PERCENT_MAX,
                        settings.WHEEL_PERCENT_CENTER
                        + settings.CORRIDOR_CENTER_STEER_GAIN_PCT * corridor_mid,
                    ),
                )
                return (True, center_wheel, safe_spd, mid_dir)

        # Case 2B: Single solid border or front-crossing hairpin wall -> resolve turn direction first
        # so inside-overshoot and inner-wall safety guards protect EVERY resolved turn direction
        nav_dir = (
            nav_decision.direction
            if (nav_decision is not None and nav_decision.committed and nav_decision.direction != 0)
            else 0
        )
        turn_dir = (
            tm_direction
            if tm_direction != 0
            else (self._committed_turn_dir if self._committed_turn_dir != 0 else nav_dir)
        )
        # Single-wall anti-breach guard: if zero near dashes are visible and an unambiguous close single outer
        # wall directly blocks the car, never let a stale opposite turn lock steer straight through that wall!
        open_bias = vision.open_corridor_bias
        single_left_wall_close = (
            not vision.near_dashed_valid
            and vision.boundary_visible
            and left_x is not None
            and right_x is None
            and (
                vision.boundary_side == settings.BOUNDARY_SIDE_LEFT
                or left_x <= 0.0
            )
            and open_bias >= -settings.BOUNDARY_OPEN_BIAS_RECONCILE_MIN
            and (
                front_dist <= settings.FRONT_WALL_FULL_LOCK_DIST_NORM
                or vision.boundary_margin <= settings.BOUNDARY_TURN_FULL_LOCK_MARGIN
            )
        )
        single_right_wall_close = (
            not vision.near_dashed_valid
            and vision.boundary_visible
            and right_x is not None
            and left_x is None
            and (
                vision.boundary_side == settings.BOUNDARY_SIDE_RIGHT
                or right_x >= 0.0
            )
            and open_bias <= settings.BOUNDARY_OPEN_BIAS_RECONCILE_MIN
            and (
                front_dist <= settings.FRONT_WALL_FULL_LOCK_DIST_NORM
                or vision.boundary_margin <= settings.BOUNDARY_TURN_FULL_LOCK_MARGIN
            )
        )
        wall_override_active = False
        if single_left_wall_close and turn_dir <= 0:
            turn_dir = 1
            wall_override_active = True
            self._nav_voter.reset()
            self._turn_memory.reset()
        elif single_right_wall_close and turn_dir >= 0:
            turn_dir = -1
            wall_override_active = True
            self._nav_voter.reset()
            self._turn_memory.reset()
        if turn_dir == 0 and vision.boundary_visible:
            is_front_wall = front_dist < settings.FRONT_WALL_FULL_LOCK_DIST_NORM
            if vision.boundary_margin <= settings.BOUNDARY_TURN_FULL_LOCK_MARGIN:
                if abs(vision.e_near) >= settings.BOUNDARY_OVERSHOOT_RELEASE_ERR:
                    turn_dir = 1 if vision.e_near > 0.0 else -1
                elif abs(vision.tracking.last_known_lane_side) > settings.LANE_SIDE_DEADBAND:
                    # Car is directly on top of a side border -> steer back toward known road side
                    turn_dir = 1 if vision.tracking.last_known_lane_side > 0.0 else -1
            elif not is_front_wall and vision.boundary_margin <= settings.BOUNDARY_TURN_TIGHT_MARGIN_NORM:
                if vision.boundary_side == settings.BOUNDARY_SIDE_LEFT:
                    turn_dir = 1
                elif vision.boundary_side == settings.BOUNDARY_SIDE_RIGHT:
                    turn_dir = -1
            if turn_dir == 0 and abs(vision.open_corridor_bias) >= settings.WALL_OPEN_BIAS_THRESHOLD:
                turn_dir = 1 if vision.open_corridor_bias > 0.0 else -1
            elif (
                turn_dir == 0
                and vision.boundary_margin > settings.BOUNDARY_TURN_TIGHT_MARGIN_NORM
                and abs(vision.boundary_slope) >= settings.APEX_HUG_MIN_SLOPE_RAD
            ):
                # Border is comfortably far away and curving -> follow its curve direction around the corner
                turn_dir = 1 if vision.boundary_slope > 0.0 else -1
            elif turn_dir == 0 and vision.boundary_side == settings.BOUNDARY_SIDE_LEFT:
                turn_dir = 1
            elif turn_dir == 0 and vision.boundary_side == settings.BOUNDARY_SIDE_RIGHT:
                turn_dir = -1
            elif turn_dir == 0 and abs(vision.boundary_slope) > settings.STRAIGHT_SLOPE_DEADBAND_RAD:
                turn_dir = 1 if vision.boundary_slope > 0.0 else -1

        # Inner-wall safety guard: require BOTH left and right borders visible (left_x < right_x)
        # to prove geometrically which border is the genuine inner wall (never mis-trigger on a lone
        # border when only one wall is visible, such as a sweeping outer wall or recovery from the outer edge).
        both_borders_ordered = (
            left_x is not None and right_x is not None and left_x < 0.0 < right_x
        )
        right_inner_critical = (
            both_borders_ordered
            and right_x is not None
            and right_x > 0.0
            and right_x < settings.NAV_COMMIT_WALL_ESCAPE_MARGIN
        )
        left_inner_critical = (
            both_borders_ordered
            and left_x is not None
            and left_x < 0.0
            and (-left_x) < settings.NAV_COMMIT_WALL_ESCAPE_MARGIN
        )
        dashes_prove_outside_room = (
            vision.near_dashed_valid
            and turn_dir != 0
            and (
                (vision.e_near * float(turn_dir)) > settings.LIVE_LOCK_INNER_BREACH_MAX_SAME_SIDE_EN
                or (vision.e_far * float(turn_dir)) >= settings.LIVE_LOCK_INNER_BREACH_MAX_FAR_ERR
            )
        )
        inner_wall_critical = (
            turn_dir != 0
            and vision.boundary_visible
            and not dashes_prove_outside_room
            and front_dist > settings.FRONT_WALL_FULL_LOCK_DIST_NORM
            and ((turn_dir > 0 and right_inner_critical) or (turn_dir < 0 and left_inner_critical))
        )
        # Only release to outward counter-steer if car threatens the inner solid border
        # (visible inner wall critical OR dash displaced to extreme inner edge >= 0.72);
        # never drop BOUNDARY_GUIDED_TURN (RIGHT) below 50% when safely inside the corridor!
        extreme_inside_breach = (
            (vision.e_near * float(turn_dir)) <= -settings.CORNER_INSIDE_EDGE_BREACH_EN
        )
        inside_overshot = (
            turn_dir != 0
            and real_dash_count >= settings.MIN_POINTS_FOR_SLOPE
            and (
                (
                    inner_wall_critical
                    and (vision.e_near * float(turn_dir)) <= -settings.BOUNDARY_OVERSHOOT_RELEASE_ERR
                )
                or extreme_inside_breach
            )
        )
        if inside_overshot:
            recovery_wheel = max(
                settings.WHEEL_PERCENT_MIN,
                min(
                    settings.WHEEL_PERCENT_MAX,
                    settings.WHEEL_PERCENT_CENTER
                    + settings.CORRIDOR_CENTER_STEER_GAIN_PCT * vision.e_near,
                ),
            )
            return (True, recovery_wheel, safe_spd, -turn_dir)

        if inner_wall_critical:
            inner_clearance = (
                float(right_x)
                if (turn_dir > 0 and right_x is not None)
                else float(-(left_x if left_x is not None else 0.0))
            )
            raw_tightness = max(
                0.0,
                min(
                    1.0,
                    (settings.NAV_COMMIT_WALL_ESCAPE_MARGIN - inner_clearance)
                    / max(settings.EPSILON_SAFE_DIV, settings.NAV_COMMIT_WALL_ESCAPE_MARGIN),
                ),
            )
            inner_tightness = (
                settings.BOUNDARY_INNER_WALL_MIN_TIGHTNESS
                + (1.0 - settings.BOUNDARY_INNER_WALL_MIN_TIGHTNESS) * raw_tightness
            )
            escape_wheel = max(
                settings.WHEEL_PERCENT_MIN,
                min(
                    settings.WHEEL_PERCENT_MAX,
                    settings.WHEEL_PERCENT_CENTER
                    - float(turn_dir) * settings.BOUNDARY_INNER_WALL_ESCAPE_OFFSET_PCT * inner_tightness,
                ),
            )
            return (True, escape_wheel, safe_spd, -turn_dir)

        should_engage = tm_executing or (vision.boundary_visible and turn_dir != 0)
        if not should_engage or turn_dir == 0:
            return (False, settings.WHEEL_PERCENT_CENTER, base_speed_pct, 0)

        # Simulator inside-wall overshoot guard: if car is already far inside the turn (dashed center
        # lies strongly to the opposite side), steer gently away from the inner border instead of locking into it.
        if (
            not self._is_live_rc_source
            and not wall_override_active
            and front_dist > settings.FRONT_WALL_FULL_LOCK_DIST_NORM
            and (vision.cross_track_error * float(turn_dir))
            <= -settings.F1_SIM_BOUNDARY_INSIDE_OVERSHOOT_LAT
        ):
            escape_wheel = max(
                settings.WHEEL_PERCENT_MIN,
                min(
                    settings.WHEEL_PERCENT_MAX,
                    settings.WHEEL_PERCENT_CENTER
                    - float(turn_dir) * settings.BOUNDARY_INNER_WALL_ESCAPE_OFFSET_PCT,
                ),
            )
            return (True, escape_wheel, safe_spd, -turn_dir)

        # Ramp decisively up to TRUE FULL LOCK (0% / 100%) on tight walls or committed turns
        tight_wall = vision.boundary_visible and (
            vision.boundary_margin <= settings.BOUNDARY_TURN_FULL_LOCK_MARGIN
            or front_dist <= settings.FRONT_WALL_FULL_LOCK_DIST_NORM
        )
        committed_full_lock = (
            self._is_live_rc_source
            and (
                self._committed_turn_dir == turn_dir
                or (nav_decision is not None and nav_decision.committed and nav_decision.direction == turn_dir)
            )
        )
        if tm_executing and tm_wheel_override is not None and not wall_override_active:
            wheel_pct = tm_wheel_override
        elif tight_wall or committed_full_lock or wall_override_active:
            wheel_pct = (
                settings.WHEEL_PERCENT_MAX
                if turn_dir > 0
                else settings.WHEEL_PERCENT_MIN
            )
        else:
            clearance = (
                min(vision.boundary_margin, front_dist)
                if vision.boundary_visible
                else settings.BOUNDARY_DEFAULT_MARGIN
            )
            tightness = max(
                0.0,
                min(
                    1.0,
                    (settings.BOUNDARY_TURN_TIGHT_MARGIN_NORM - clearance)
                    / max(settings.EPSILON_SAFE_DIV, settings.BOUNDARY_TURN_TIGHT_MARGIN_NORM),
                ),
            )
            steer_offset = (
                settings.BOUNDARY_TURN_BASE_STEER_OFFSET_PCT
                + settings.BOUNDARY_TURN_WALL_REPULSION_GAIN_PCT * tightness
            )
            wheel_pct = max(
                settings.WHEEL_PERCENT_MIN,
                min(
                    settings.WHEEL_PERCENT_MAX,
                    settings.WHEEL_PERCENT_CENTER + float(turn_dir) * steer_offset,
                ),
            )

        # Monotonic guarantee: BOUNDARY_GUIDED_TURN in turn_dir NEVER crosses 50% into counter-steer
        if turn_dir > 0:
            wheel_pct = max(
                wheel_pct,
                settings.WHEEL_PERCENT_CENTER + settings.BOUNDARY_TURN_MIN_OFFSET_PCT,
            )
        elif turn_dir < 0:
            wheel_pct = min(
                wheel_pct,
                settings.WHEEL_PERCENT_CENTER - settings.BOUNDARY_TURN_MIN_OFFSET_PCT,
            )

        return (True, wheel_pct, safe_spd, turn_dir)

    def _compute_chain_tip_x_norm(self, vision: VisionResult) -> float:
        """Compute normalized horizontal position [-1.0, 1.0] of the top-most chained dash.

        input: vision (VisionResult)
        output: normalized chain-tip x coordinate in [-1.0, 1.0] relative to calibrated camera center
        """
        if not vision.tracking.dashed_points or vision.frame_width <= 0:
            return 0.0
        center_frac = 0.5 + (self._profile.camera_center_offset_pct / settings.PERCENT_SCALE)
        clamped_frac = max(
            settings.CAMERA_CENTER_FRACTION_MIN,
            min(settings.CAMERA_CENTER_FRACTION_MAX, center_frac),
        )
        cal_center_x = float(vision.frame_width) * clamped_frac
        half_w = max(1.0, float(vision.frame_width) * 0.5)
        tip_x = float(vision.tracking.dashed_points[-1][0])
        return max(-1.0, min(1.0, (tip_x - cal_center_x) / half_w))

    def _apply_turn_commitment(
        self,
        vision: VisionResult,
        wheel_pct: float,
        speed_pct: float,
        near_slope: float,
        far_slope: float = 0.0,
        corridor_centered: bool = False,
    ) -> tuple[float, float, bool, float]:
        """Latch hard turn commitment with fast S-turn reversal and inside-apex overshoot release.

        input: vision (VisionResult), wheel_pct (float), speed_pct (float), near_slope (float), far_slope (float), corridor_centered (bool)
        output: tuple of (wheel_pct, speed_pct, commit_holding, effective_lane_side)
        """
        num_dashes = len(vision.tracking.dashed_points)
        detected = vision.tracking.detected
        trusted_frame = bool(detected and vision.confidence >= settings.TURN_CONFIRM_MIN_CONFIDENCE)
        near_slp = near_slope
        lat_err = vision.cross_track_error

        # 0. Fast S-Turn Flip: 2 consecutive trusted frames inside corridor (< 1.0 lane widths)
        #    curving strongly opposite immediately release old lock
        if self._committed_turn_dir != 0 and trusted_frame:
            opp_dir = -self._committed_turn_dir
            in_corridor = abs(vision.e_far) < settings.S_CURVE_REVERSAL_ARM_CORRIDOR
            opp_signal = in_corridor and (
                (far_slope * float(opp_dir)) >= settings.S_TURN_FLIP_MIN_FAR_SLOPE_RAD
                or (vision.e_far * float(opp_dir)) >= settings.S_TURN_FLIP_MIN_FAR_ERR
            )
            if opp_signal:
                self._commit_opposite_streak += 1
                if self._commit_opposite_streak >= settings.S_TURN_FLIP_CONFIRM_FRAMES:
                    self._committed_turn_dir = 0
                    self._turn_commit_frames = 0
                    self._turn_clear_streak = 0
                    self._commit_opposite_streak = 0
            else:
                self._commit_opposite_streak = 0
        else:
            self._commit_opposite_streak = 0

        # 1. Detect sharp corner entry ONLY on trusted frames when not already close to the inside wall
        right_inner_close = (
            vision.boundary_visible
            and vision.boundary.right_border_x_norm is not None
            and vision.boundary.right_border_x_norm <= settings.APEX_HUG_HARD_INNER_WALL_MARGIN
        )
        left_inner_close = (
            vision.boundary_visible
            and vision.boundary.left_border_x_norm is not None
            and (-vision.boundary.left_border_x_norm) <= settings.APEX_HUG_HARD_INNER_WALL_MARGIN
        )
        sharp_right = (
            trusted_frame
            and not right_inner_close
            and vision.e_near > -settings.TURN_COMMIT_MAX_INSIDE_ERR
            and (
                near_slp >= settings.TURN_COMMIT_SLOPE_RAD
                or (
                    near_slp >= settings.TURN_COMMIT_EDGE_SLOPE_RAD
                    and lat_err >= settings.TURN_COMMIT_EDGE_LATERAL_ERR
                )
            )
        )
        sharp_left = (
            trusted_frame
            and not left_inner_close
            and vision.e_near < settings.TURN_COMMIT_MAX_INSIDE_ERR
            and (
                near_slp <= -settings.TURN_COMMIT_SLOPE_RAD
                or (
                    near_slp <= -settings.TURN_COMMIT_EDGE_SLOPE_RAD
                    and lat_err <= -settings.TURN_COMMIT_EDGE_LATERAL_ERR
                )
            )
        )

        if sharp_right:
            self._committed_turn_dir = 1
            self._turn_commit_frames = settings.TURN_COMMIT_HOLD_FRAMES
            self._turn_clear_streak = 0
        elif sharp_left:
            self._committed_turn_dir = -1
            self._turn_commit_frames = settings.TURN_COMMIT_HOLD_FRAMES
            self._turn_clear_streak = 0
        elif self._committed_turn_dir != 0:
            # 2. Clear commitment ONLY after consecutive trusted frames confirm BOTH near AND far dashes are straight
            aligned_center = (
                trusted_frame
                and num_dashes >= settings.TURN_COMMIT_CLEAR_MIN_DASHES
                and abs(lat_err) <= settings.TURN_COMMIT_CLEAR_LATERAL_ERR
                and abs(near_slp) <= settings.TURN_COMMIT_CLEAR_SLOPE_RAD
                and abs(far_slope) <= settings.TURN_EXIT_MAX_FAR_SLOPE_RAD
                and abs(vision.slope.curvature) <= settings.TURN_EXIT_MAX_CURVATURE
                and abs(vision.e_far) <= settings.TURN_EXIT_MAX_FAR_ERR
            )
            verified_opposite = (
                trusted_frame
                and num_dashes >= settings.TURN_COMMIT_OPPOSITE_MIN_DASHES
                and (near_slp * float(self._committed_turn_dir))
                <= -settings.TURN_COMMIT_OPPOSITE_SLOPE_RAD
            )
            overshot_inside = (
                detected
                and (vision.e_near * float(self._committed_turn_dir))
                <= -settings.TURN_MEMORY_EXIT_MAX_LATERAL
            )
            inner_wall_close = (
                (self._committed_turn_dir > 0 and right_inner_close)
                or (self._committed_turn_dir < 0 and left_inner_close)
            )
            if overshot_inside or inner_wall_close:
                # Car already rotated past apex or closed onto inner solid border -> yield to closed-loop centering
                self._committed_turn_dir = 0
                self._turn_commit_frames = 0
                self._turn_clear_streak = 0
            elif aligned_center:
                self._turn_clear_streak += 1
                if self._turn_clear_streak >= settings.TURN_COMMIT_CLEAR_STREAK:
                    self._committed_turn_dir = 0
                    self._turn_commit_frames = 0
                    self._turn_clear_streak = 0
            elif verified_opposite:
                self._committed_turn_dir = -self._committed_turn_dir
                self._turn_commit_frames = settings.TURN_COMMIT_HOLD_FRAMES
                self._turn_clear_streak = 0
            else:
                self._turn_clear_streak = 0

        effective_lane_side = (
            float(self._committed_turn_dir)
            if self._committed_turn_dir != 0
            else vision.tracking.last_known_lane_side
        )

        if self._committed_turn_dir == 0 or corridor_centered:
            return (wheel_pct, speed_pct, False, effective_lane_side)

        # 3. Active commitment: hold full lock on dash dropout (0-1 dashes); NEVER reset wheel to 50% mid-turn
        effective_pts = (
            len(vision.tracking.center_points)
            if vision.tracking.reconstructed_from_borders
            else num_dashes
        )
        sparse_or_lost = (not detected) or (effective_pts < settings.TURN_COMMIT_CLEAR_MIN_DASHES)
        if sparse_or_lost:
            if self._turn_commit_frames > 0:
                self._turn_commit_frames -= 1
                lock_wheel = (
                    settings.TURN_COMMIT_LOCK_WHEEL_RIGHT_PCT
                    if self._committed_turn_dir > 0
                    else settings.TURN_COMMIT_LOCK_WHEEL_LEFT_PCT
                )
                min_curve_cfg = (
                    self._profile.real_min_curve_speed_pct
                    if self._is_live_rc_source
                    else self._profile.min_curve_speed_pct
                )
                hold_speed = max(
                    speed_pct,
                    min_curve_cfg * settings.TURN_COMMIT_SPEED_FACTOR,
                )
                return (lock_wheel, hold_speed, True, effective_lane_side)
            return (wheel_pct, speed_pct, False, effective_lane_side)

        return (wheel_pct, speed_pct, False, effective_lane_side)

    @staticmethod
    def _compute_manual_command(
        manual_input: Optional[ManualInputState],
    ) -> ControlCommand:
        """Translate WASD/Arrow manual keyboard state into a ControlCommand.

        Description:
            Maps Left/Right keys symmetrically around 50% steering and
            Forward/Backward keys to safe manual speed percentages.

        Args:
            manual_input (Optional[ManualInputState]): Pressed key flags.

        Returns:
            ControlCommand: Manual driving command.
        """
        keys = manual_input if manual_input is not None else ManualInputState()
        steer_delta = 0.0
        if keys.left and not keys.right:
            steer_delta = -settings.MANUAL_STEER_STEP_PCT
        elif keys.right and not keys.left:
            steer_delta = settings.MANUAL_STEER_STEP_PCT

        wheel_pct = max(
            settings.WHEEL_PERCENT_MIN,
            min(settings.WHEEL_PERCENT_MAX, settings.WHEEL_PERCENT_CENTER + steer_delta),
        )

        allow_reverse = False
        if keys.forward and not keys.backward:
            if keys.speed_override_pct is not None:
                speed_pct = max(
                    settings.MANUAL_SPEED_MIN_PCT,
                    min(settings.SPEED_PERCENT_MAX, float(keys.speed_override_pct)),
                )
            else:
                speed_pct = settings.MANUAL_DRIVE_SPEED_PCT
        elif keys.backward and not keys.forward:
            if keys.speed_override_pct is not None:
                rev_mag = max(
                    settings.MANUAL_REVERSE_MIN_PCT,
                    min(settings.SPEED_PERCENT_MAX, float(keys.speed_override_pct)),
                )
                speed_pct = -rev_mag
            else:
                speed_pct = settings.MANUAL_REVERSE_SPEED_PCT
            allow_reverse = True
        else:
            speed_pct = settings.SPEED_PERCENT_MIN

        return ControlCommand(
            wheel_pct=wheel_pct,
            speed_pct=speed_pct,
            mode=settings.MODE_MANUAL,
            emergency_stop=False,
            allow_reverse=allow_reverse,
        )

    @staticmethod
    def _is_finite_float(val: object) -> bool:
        """Return True if value converts cleanly to a finite float.

        input: val (object)
        output: bool
        """
        try:
            return math.isfinite(float(val))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _safe_finite_float(val: object, default: float) -> float:
        """Convert value to a finite float or return default fallback.

        input: val (object), default (float)
        output: finite float
        """
        try:
            fval = float(val)  # type: ignore[arg-type]
            return fval if math.isfinite(fval) else default
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _compute_inner_wall_margin(vision: VisionResult, turn_dir: int) -> Optional[float]:
        """Compute normalized clearance to the inner solid road border for the active turn direction.

        input: vision (VisionResult), turn_dir (int) active turn sign (+1 RIGHT, -1 LEFT, 0 NONE)
        output: non-negative normalized inner-wall clearance float, or None when inner wall is absent/unconfirmed
        """
        if turn_dir == 0 or not vision.boundary_visible:
            return None
        left_x = vision.boundary.left_border_x_norm
        right_x = vision.boundary.right_border_x_norm
        if left_x is not None and not math.isfinite(float(left_x)):
            left_x = None
        if right_x is not None and not math.isfinite(float(right_x)):
            right_x = None
        both_ordered = left_x is not None and right_x is not None and left_x < 0.0 < right_x
        if turn_dir > 0 and right_x is not None and right_x > 0.0:
            if both_ordered or vision.boundary_side == settings.BOUNDARY_SIDE_RIGHT:
                return max(0.0, float(right_x))
        elif turn_dir < 0 and left_x is not None and left_x < 0.0:
            if both_ordered or vision.boundary_side == settings.BOUNDARY_SIDE_LEFT:
                return max(0.0, float(-left_x))
        return None

    def _update_live_full_lock_hold(
        self,
        vision: VisionResult,
        num_dashes: int,
        comp_near_slope: float,
        comp_far_slope: float,
        comp_far_err: float,
        hairpin_full_lock_active: bool,
        boundary_turn_active: bool,
        corridor_centered: bool,
        tier2_dir: int,
        nav_decision: NavigationIntentDecision,
        raw_wheel_pct: float,
        raw_speed_pct: float,
    ) -> Tuple[float, float, bool]:
        """Hold continuous 100%/0% full lock on Live RC turns until >= 2 dashed lines confirm straight exit or opposite S-curve.

        input: vision (VisionResult), num_dashes (int), comp_near_slope (float), comp_far_slope (float), comp_far_err (float), hairpin_full_lock_active (bool), boundary_turn_active (bool), corridor_centered (bool), tier2_dir (int), nav_decision (NavigationIntentDecision), raw_wheel_pct (float), raw_speed_pct (float)
        output: tuple of (wheel_pct, speed_pct, lock_holding_active)
        """
        # 1. Check whether a new live full-lock turn should latch right now
        if self._live_lock_dir == 0:
            if hairpin_full_lock_active:
                new_dir = 1 if raw_wheel_pct > settings.WHEEL_PERCENT_CENTER else (
                    -1 if raw_wheel_pct < settings.WHEEL_PERCENT_CENTER else 0
                )
                if new_dir != 0:
                    self._live_lock_dir = new_dir
                    self._live_lock_straight_streak = 0
                    self._live_lock_opposite_streak = 0
                    self._live_lock_blind_frames = 0
                    return (raw_wheel_pct, raw_speed_pct, True)
            elif boundary_turn_active and not corridor_centered and tier2_dir != 0:
                genuine_corner_wall = (
                    vision.front_wall_distance_norm <= settings.FRONT_WALL_FULL_LOCK_DIST_NORM
                    or abs(comp_near_slope) >= settings.LIVE_FULL_LOCK_ENTRY_SLOPE_RAD
                    or (
                        not vision.near_dashed_valid
                        and vision.boundary_margin <= settings.BOUNDARY_TURN_FULL_LOCK_MARGIN
                    )
                )
                if genuine_corner_wall and (
                    raw_wheel_pct >= settings.WHEEL_PERCENT_MAX - settings.EPSILON_SAFE_DIV
                    or raw_wheel_pct <= settings.WHEEL_PERCENT_MIN + settings.EPSILON_SAFE_DIV
                ):
                    self._live_lock_dir = tier2_dir
                    self._live_lock_straight_streak = 0
                    self._live_lock_opposite_streak = 0
                    self._live_lock_blind_frames = 0
                    self._live_wall_handoff_streak = 0
                    return (raw_wheel_pct, raw_speed_pct, True)
            return (raw_wheel_pct, raw_speed_pct, False)

        # 2. Active full-lock hold: evaluate ONLY verified exit conditions (wrong-way guard, wall override, straight exit, S-curve flip, inner wall, blind timeout)
        lock_dir = self._live_lock_dir
        has_verified_dashes = vision.near_dashed_valid and num_dashes >= settings.MIN_POINTS_FOR_SLOPE

        # Wrong-way consensus sanity flip: NEVER hold full lock opposite to committed nav_decision when
        # either strong far dashes OR a close blocking outer wall directly confirm the true corner direction!
        if nav_decision.committed and nav_decision.direction == -lock_dir:
            nav_true_dir = nav_decision.direction
            far_confirms_true = (
                float(vision.e_far) * float(nav_true_dir) >= settings.LIVE_LOCK_WRONG_WAY_EF_MIN
            )
            blocking_wall_confirms_true = (
                vision.boundary_visible
                and vision.front_wall_distance_norm <= settings.LIVE_LOCK_WRONG_WAY_WALL_DIST_MAX
                and (
                    (nav_true_dir > 0 and vision.boundary_side == settings.BOUNDARY_SIDE_LEFT)
                    or (nav_true_dir < 0 and vision.boundary_side == settings.BOUNDARY_SIDE_RIGHT)
                )
            )
            if far_confirms_true or blocking_wall_confirms_true:
                self._live_lock_dir = nav_true_dir
                self._live_lock_straight_streak = 0
                self._live_lock_opposite_streak = 0
                self._live_lock_inner_breach_streak = 0
                self._live_lock_blind_frames = 0
                corrected_wheel = (
                    settings.WHEEL_PERCENT_MAX
                    if nav_true_dir > 0
                    else settings.WHEEL_PERCENT_MIN
                )
                return (
                    corrected_wheel,
                    min(raw_speed_pct, self._profile.real_max_safe_corner_speed_pct),
                    True,
                )

        # Urgent single close outer wall override: if a genuine side wall sits clearly on its true side
        # (e.g. left_border_x_norm <= -0.15) with imminent front-wall collision (<= 0.22) and no dashes,
        # hand off immediately to escape the wall (never triggers on ambiguous center-crossing sweeps!).
        lb_now = vision.boundary.left_border_x_norm
        rb_now = vision.boundary.right_border_x_norm
        urgent_left_wall_only = (
            tier2_dir > 0
            and lb_now is not None
            and rb_now is None
            and lb_now <= -settings.LIVE_LOCK_URGENT_WALL_HANDOFF_MIN_SIDE_X
        )
        urgent_right_wall_only = (
            tier2_dir < 0
            and rb_now is not None
            and lb_now is None
            and rb_now >= settings.LIVE_LOCK_URGENT_WALL_HANDOFF_MIN_SIDE_X
        )
        if (
            boundary_turn_active
            and not corridor_centered
            and not vision.near_dashed_valid
            and tier2_dir == -lock_dir
            and vision.boundary_visible
            and vision.front_wall_distance_norm <= settings.LIVE_LOCK_URGENT_WALL_HANDOFF_DIST_NORM
            and abs(vision.boundary_slope) <= settings.LIVE_LOCK_URGENT_WALL_MAX_SLOPE_RAD
            and (urgent_left_wall_only or urgent_right_wall_only)
        ):
            self._live_lock_dir = tier2_dir
            self._live_lock_straight_streak = 0
            self._live_lock_opposite_streak = 0
            self._live_lock_inner_breach_streak = 0
            self._live_lock_blind_frames = 0
            self._live_wall_handoff_streak = 0
            return (raw_wheel_pct, raw_speed_pct, True)

        if has_verified_dashes:
            self._live_lock_blind_frames = 0
        else:
            self._live_lock_blind_frames += 1

        # Past-apex overshoot release: if >= 2 dashes prove the car already rotated well inside the lane
        # AND the far road ahead is NO LONGER curving in lock_dir, release full lock smoothly to closed-loop!
        if (
            has_verified_dashes
            and (float(vision.e_near) * float(lock_dir)) <= -settings.LIVE_LOCK_OVERSHOOT_RELEASE_EN
            and (float(vision.e_far) * float(lock_dir)) <= settings.LIVE_LOCK_OVERSHOOT_MAX_EF
        ):
            self._live_lock_dir = 0
            self._live_lock_straight_streak = 0
            self._live_lock_opposite_streak = 0
            self._live_lock_inner_breach_streak = 0
            self._live_lock_blind_frames = 0
            self._live_wall_handoff_streak = 0
            self._committed_turn_dir = 0
            self._turn_commit_frames = 0
            self._nav_voter.reset()
            self._turn_memory.reset()
            return (raw_wheel_pct, raw_speed_pct, False)

        # Genuine inner-wall critical breach (strictly requiring left_x < 0 < right_x on true sides,
        # confirmed for 2 consecutive frames, AND NOT contradicted by near or far dashes still curving in lock_dir!)
        left_b = vision.boundary.left_border_x_norm
        right_b = vision.boundary.right_border_x_norm
        both_strict = (
            vision.boundary_visible
            and left_b is not None
            and right_b is not None
            and left_b < 0.0 < right_b
            and vision.front_wall_distance_norm > settings.FRONT_WALL_FULL_LOCK_DIST_NORM
        )
        near_dash_proves_room = (
            vision.near_dashed_valid
            and (
                (vision.e_near * float(lock_dir)) > settings.LIVE_LOCK_INNER_BREACH_MAX_SAME_SIDE_EN
                or (vision.e_far * float(lock_dir)) >= settings.LIVE_LOCK_INNER_BREACH_MAX_FAR_ERR
            )
        )
        inner_wall_breach_now = (
            both_strict
            and not near_dash_proves_room
            and (
                (lock_dir > 0 and right_b < settings.NAV_COMMIT_WALL_ESCAPE_MARGIN)
                or (lock_dir < 0 and (-left_b) < settings.NAV_COMMIT_WALL_ESCAPE_MARGIN)
            )
        )
        if inner_wall_breach_now:
            self._live_lock_inner_breach_streak += 1
            if self._live_lock_inner_breach_streak >= settings.LIVE_LOCK_INNER_BREACH_CONFIRM_FRAMES:
                self._live_lock_dir = 0
                self._live_lock_straight_streak = 0
                self._live_lock_opposite_streak = 0
                self._live_lock_inner_breach_streak = 0
                self._live_lock_blind_frames = 0
                return (raw_wheel_pct, raw_speed_pct, False)
        else:
            self._live_lock_inner_breach_streak = 0

        # Sub-radius hairpin anti-wall K-turn safety net: if nose is inches from the outer wall while blind at
        # 100% lock (car physically cannot clear the box wall forward), trigger a crisp 0.27s counter-steered reverse!
        if (
            self._fsm.auto_recovery_enabled
            and num_dashes == 0
            and self._live_lock_blind_frames >= settings.LIVE_LOCK_WALL_KTURN_MIN_BLIND_FRAMES
            and vision.boundary_visible
            and vision.front_wall_distance_norm <= settings.LIVE_LOCK_WALL_KTURN_DIST_NORM
        ):
            self._live_kturn_frames = settings.LIVE_LOCK_WALL_KTURN_REVERSE_FRAMES
            self._live_kturn_dir = lock_dir
            self._live_lock_blind_frames = 0
            kturn_wheel = (
                settings.WHEEL_PERCENT_MIN if lock_dir > 0 else settings.WHEEL_PERCENT_MAX
            )
            return (kturn_wheel, settings.LIVE_LOCK_WALL_KTURN_REVERSE_SPEED_PCT, True)

        # Verified opposite S-curve turn (strictly requires >= 2 real dashes curving in opposite direction,
        # never flipping blindly on stale nav_decision when d=0!)
        opp_dir = -lock_dir
        opp_turn_now = has_verified_dashes and (
            (nav_decision.committed and nav_decision.direction == opp_dir)
            or (
                (comp_far_slope * float(opp_dir)) >= settings.S_CURVE_OPPOSITE_FAR_SLOPE_RAD
                and (comp_far_err * float(opp_dir)) >= settings.S_CURVE_OPPOSITE_FAR_ERR
            )
            or (comp_far_err * float(opp_dir)) >= settings.LIVE_LOCK_OPPOSITE_FAR_ERR_STRONG
        )
        if opp_turn_now:
            self._live_lock_opposite_streak += 1
            self._live_lock_straight_streak = 0
            if self._live_lock_opposite_streak >= settings.LIVE_LOCK_OPPOSITE_CONFIRM_FRAMES:
                self._live_lock_dir = opp_dir
                self._live_lock_opposite_streak = 0
                self._live_lock_inner_breach_streak = 0
                flipped_wheel = (
                    settings.WHEEL_PERCENT_MAX
                    if opp_dir > 0
                    else settings.WHEEL_PERCENT_MIN
                )
                return (
                    flipped_wheel,
                    min(raw_speed_pct, self._profile.real_max_safe_corner_speed_pct),
                    True,
                )
        else:
            self._live_lock_opposite_streak = 0

        # Verified straight exit when >= 2 real dashes confirm either:
        # (a) sustained measured camera straight alignment (2 frames), OR
        # (b) immediate F1 early unwind when >=18 deg of pending rotation is already in-flight in the 170ms pipe
        #     and latency-compensated near/far slopes have already crossed straight!
        raw_ns = abs(float(vision.slope.near_slope)) if math.isfinite(vision.slope.near_slope) else 1.0
        raw_fs = abs(float(vision.slope.far_slope)) if math.isfinite(vision.slope.far_slope) else 1.0
        raw_ef = abs(float(vision.e_far)) if math.isfinite(vision.e_far) else 1.0
        pred_pose = self._latency_comp.predict_pose()
        latency_anticipated_exit = (
            has_verified_dashes
            and self._latency_comp.latency_ms >= settings.REAL_LATENCY_DAMP_MIN_MS
            and abs(float(pred_pose.yaw_rad)) >= settings.LIVE_LOCK_LAT_EXIT_MIN_PRED_YAW_RAD
            and raw_ns <= settings.LIVE_LOCK_LAT_EXIT_MAX_RAW_NEAR_RAD
            and raw_fs <= settings.LIVE_LOCK_LAT_EXIT_MAX_RAW_FAR_RAD
            and raw_ef <= settings.LIVE_LOCK_LAT_EXIT_MAX_RAW_EF
            and (comp_near_slope * float(lock_dir)) <= settings.LIVE_LOCK_LAT_EXIT_MAX_COMP_NEAR_RAD
            and (comp_far_slope * float(lock_dir)) <= settings.LIVE_LOCK_LAT_EXIT_MAX_COMP_FAR_RAD
        )
        if latency_anticipated_exit:
            self._live_lock_dir = 0
            self._live_lock_straight_streak = 0
            self._live_lock_opposite_streak = 0
            self._live_lock_blind_frames = 0
            self._committed_turn_dir = 0
            self._turn_commit_frames = 0
            self._nav_voter.reset()
            self._turn_memory.reset()
            return (raw_wheel_pct, raw_speed_pct, False)
        straight_exit_now = (
            has_verified_dashes
            and raw_ns <= settings.LIVE_LOCK_EXIT_MAX_NEAR_SLOPE_RAD
            and raw_fs <= settings.LIVE_LOCK_EXIT_MAX_FAR_SLOPE_RAD
            and raw_ef <= settings.LIVE_LOCK_EXIT_MAX_FAR_ERR
        )
        if straight_exit_now:
            self._live_lock_straight_streak += 1
            if self._live_lock_straight_streak >= settings.LIVE_LOCK_EXIT_STRAIGHT_FRAMES:
                self._live_lock_dir = 0
                self._live_lock_straight_streak = 0
                self._live_lock_opposite_streak = 0
                self._live_lock_blind_frames = 0
                self._committed_turn_dir = 0
                self._turn_commit_frames = 0
                self._nav_voter.reset()
                self._turn_memory.reset()
                return (raw_wheel_pct, raw_speed_pct, False)
        else:
            self._live_lock_straight_streak = 0

        # Blind timeout fallback so prolonged off-mat loss can transition cleanly into K-turn recovery
        if self._live_lock_blind_frames >= settings.LIVE_LOCK_MAX_BLIND_HOLD_FRAMES:
            self._live_lock_dir = 0
            self._live_lock_straight_streak = 0
            self._live_lock_opposite_streak = 0
            self._live_lock_blind_frames = 0
            return (raw_wheel_pct, raw_speed_pct, False)

        # Hold continuous 100.0% / 0.0% full lock, with smooth apex-inner modulation when car is already deep
        # on the inside of the dashed line (prevents cutting across the inner border on medium-radius turns
        # while NEVER crossing 50% into counter-steer!).
        lock_offset = settings.WHEEL_PERCENT_CENTER
        if has_verified_dashes and vision.front_wall_distance_norm > settings.FRONT_WALL_FULL_LOCK_DIST_NORM:
            inside_en = -(float(vision.e_near) * float(lock_dir))
            if inside_en > settings.LIVE_LOCK_INNER_EASE_START_EN:
                ease_span = max(
                    settings.EPSILON_SAFE_DIV,
                    settings.LIVE_LOCK_INNER_EASE_FULL_EN - settings.LIVE_LOCK_INNER_EASE_START_EN,
                )
                ease_frac = min(1.0, (inside_en - settings.LIVE_LOCK_INNER_EASE_START_EN) / ease_span)
                lock_offset = settings.WHEEL_PERCENT_CENTER - ease_frac * (
                    settings.WHEEL_PERCENT_CENTER - settings.LIVE_LOCK_INNER_EASE_MIN_OFFSET_PCT
                )
        held_wheel = max(
            settings.WHEEL_PERCENT_MIN,
            min(
                settings.WHEEL_PERCENT_MAX,
                settings.WHEEL_PERCENT_CENTER + float(lock_dir) * lock_offset,
            ),
        )
        held_speed = min(raw_speed_pct, self._profile.real_max_safe_corner_speed_pct)
        return (held_wheel, held_speed, True)

    @staticmethod
    def apply_to_car(car: CarInterface, command: ControlCommand) -> None:
        """Dispatch a computed ``ControlCommand`` safely to any ``CarInterface``.

        Description:
            Invokes ``car.emergency_stop()`` when ``command.emergency_stop`` is
            True, otherwise forwards ``wheel_pct`` and ``speed_pct`` via
            ``car.send_control()``.

        Args:
            car (CarInterface): Active real or simulated vehicle backend.
            command (ControlCommand): Control command to execute.

        Returns:
            None.
        """
        if command.emergency_stop:
            car.emergency_stop()
        else:
            car.send_control(
                wheel_pct=command.wheel_pct,
                speed_pct=command.speed_pct,
                allow_reverse=command.allow_reverse,
            )
