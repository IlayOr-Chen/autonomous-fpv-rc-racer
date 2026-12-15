"""Autonomous Driving State Machine, Steering Slew Limiter & Anti-Oscillation Guard.

input: filtered vision metrics, dt, turn direction, road surface visibility, and live RC flag
output: deterministic 6-state driving supervisor (NORMAL_DRIVE, STABILIZE, RECOVERY_REVERSE, SHORT_REVERSE_REACQUIRE, REACQUIRE, SAFE_STOP) with K-turn recovery and anti-loop escalation
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

from src.config import settings


@dataclass(frozen=True)
class StateMachineOutput:
    """Filtered steering, throttle, reverse flag, and active state emitted per tick.

    Description:
        Output contract produced by ``DrivingStateMachine.step()`` and consumed
        directly by ``AutopilotController``.

    Args:
        wheel_pct (float): Slew-limited/filtered steering percentage in [0.0, 100.0].
        speed_pct (float): State-governed speed percentage (negative only in
            ``RECOVERY_REVERSE``).
        allow_reverse (bool): True strictly during controlled ``RECOVERY_REVERSE``.
        drive_state (str): Active state constant from ``settings``.
    """

    wheel_pct: float
    speed_pct: float
    allow_reverse: bool
    drive_state: str


class DrivingStateMachine:
    """Supervises autonomous racing stability, anti-oscillation, and off-track recovery.

    Description:
        Wraps raw PID steering and adaptive speed outputs with a steering
        slew-rate limiter, sliding-window steering oscillation detector,
        border-proximity stabilization guard, and bounded reverse recovery
        maneuver with retry cap so the vehicle never oscillates uncontrollably
        or gets stuck reversing infinitely.

    Args:
        auto_recovery_enabled (bool): Permit controlled reverse recovery when
            off-track or lane tracking is lost for sustained frames.
    """

    def __init__(self, auto_recovery_enabled: bool = True) -> None:
        """Initialize state machine in NORMAL_DRIVE with clean oscillation and K-turn recovery buffers.

        input: auto_recovery_enabled (bool) permitting controlled reverse recovery
        output: None
        """
        self._auto_recovery_enabled: bool = bool(auto_recovery_enabled)
        self._state: str = settings.DRIVE_STATE_NORMAL
        self._last_wheel_pct: float = settings.WHEEL_PERCENT_CENTER
        self._prev_raw_wheel: Optional[float] = None
        self._steer_deltas: Deque[float] = deque(maxlen=settings.OSCILLATION_WINDOW_FRAMES)
        self._steady_frames: int = 0
        self._off_track_streak: int = 0
        self._lost_lane_streak: int = 0
        self._reverse_frames: int = 0
        self._reacquire_frames: int = 0
        self._recovery_retries: int = 0
        self._ramp_frames_remaining: int = 0
        self._last_road_side: float = 0.0
        self._reverse_cooldown_frames: int = 0
        self._sim_clock_sec: float = 0.0
        self._reverse_elapsed_sec: float = 0.0
        self._reentry_elapsed_sec: float = 0.0
        self._reacquire_confirm_streak: int = 0
        self._last_turn_dir: int = 0
        self._recovery_turn_dir: int = 0
        self._recovery_timestamps: Deque[float] = deque()
        self._escalation_mult: float = 1.0
        self._consecutive_off_mat_recoveries: int = 0

    @property
    def recovery_escalation_multiplier(self) -> float:
        """Return active anti-loop reverse-duration escalation multiplier.

        input: none
        output: float escalation multiplier in [1.0, RECOVERY_MAX_ESCALATION_MULTIPLIER]
        """
        return self._escalation_mult

    @property
    def active_min_reverse_sec(self) -> float:
        """Return currently escalated minimum K-turn reverse duration in seconds.

        input: none
        output: float minimum reverse duration in seconds
        """
        max_cap = settings.RECOVERY_MAX_REVERSE_SEC * settings.RECOVERY_MAX_ESCALATION_MULTIPLIER
        return min(max_cap, settings.RECOVERY_MIN_REVERSE_SEC * self._escalation_mult)

    @property
    def active_max_reverse_sec(self) -> float:
        """Return currently escalated maximum K-turn reverse duration in seconds.

        input: none
        output: float maximum reverse duration in seconds
        """
        max_cap = settings.RECOVERY_MAX_REVERSE_SEC * settings.RECOVERY_MAX_ESCALATION_MULTIPLIER
        return min(max_cap, settings.RECOVERY_MAX_REVERSE_SEC * self._escalation_mult)

    @property
    def consecutive_off_mat_recoveries(self) -> int:
        """Return count of consecutive recoveries that finished with no visible road surface.

        input: none
        output: int consecutive off-mat recovery count
        """
        return self._consecutive_off_mat_recoveries

    @property
    def is_safe_stopped(self) -> bool:
        """Return True when the state machine has latched SAFE_STOP after repeated off-mat failures.

        input: none
        output: bool True if state is DRIVE_STATE_SAFE_STOP
        """
        return self._state == settings.DRIVE_STATE_SAFE_STOP

    @property
    def recovery_turn_dir(self) -> int:
        """Return latched turn direction (-1 LEFT, +1 RIGHT, 0 NONE) for the active K-turn maneuver.

        input: none
        output: int latched turn direction
        """
        return self._recovery_turn_dir

    @property
    def state(self) -> str:
        """Return the current driving state name.

        Description:
            Exposed for HUD rendering, GUI telemetry badges, and unit tests.

        Args:
            None.

        Returns:
            str: Active state identifier.
        """
        return self._state

    @property
    def auto_recovery_enabled(self) -> bool:
        """Return True if controlled reverse recovery is currently enabled.

        Description:
            Controlled by the GUI toggle (enabled by default in Simulation,
            explicitly opt-in for Live RC Car safety).

        Args:
            None.

        Returns:
            bool: Auto-recovery reverse toggle flag.
        """
        return self._auto_recovery_enabled

    @auto_recovery_enabled.setter
    def auto_recovery_enabled(self, enabled: bool) -> None:
        """Enable or disable controlled off-track reverse recovery dynamically.

        Description:
            If disabled while currently reversing, exits ``RECOVERY_REVERSE``
            safely back to ``STABILIZE``.

        Args:
            enabled (bool): New auto-recovery reverse setting.

        Returns:
            None.
        """
        self._auto_recovery_enabled = bool(enabled)
        if not self._auto_recovery_enabled and self._state in (
            settings.DRIVE_STATE_RECOVERY_REVERSE,
            settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
        ):
            self._state = settings.DRIVE_STATE_STABILIZE
            self._reverse_frames = 0

    def reset(self) -> None:
        """Reset state machine back to NORMAL_DRIVE and clear all temporal and escalation buffers.

        input: none
        output: None
        """
        self._state = settings.DRIVE_STATE_NORMAL
        self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER
        self._prev_raw_wheel = None
        self._steer_deltas.clear()
        self._steady_frames = 0
        self._off_track_streak = 0
        self._lost_lane_streak = 0
        self._reverse_frames = 0
        self._reacquire_frames = 0
        self._recovery_retries = 0
        self._ramp_frames_remaining = 0
        self._last_road_side = 0.0
        self._reverse_cooldown_frames = 0
        self._sim_clock_sec = 0.0
        self._reverse_elapsed_sec = 0.0
        self._reentry_elapsed_sec = 0.0
        self._reacquire_confirm_streak = 0
        self._last_turn_dir = 0
        self._recovery_turn_dir = 0
        self._recovery_timestamps.clear()
        self._escalation_mult = 1.0
        self._consecutive_off_mat_recoveries = 0

    def step(
        self,
        raw_wheel_pct: float,
        raw_speed_pct: float,
        lateral_error: float,
        lane_detected: bool,
        using_turn_memory: bool,
        near_border_proximity: float = 0.0,
        last_known_lane_side: float = 0.0,
        is_off_track: bool = False,
        off_track_side: float = 0.0,
        near_slope: float = 0.0,
        far_slope: float = 0.0,
        curvature: float = 0.0,
        num_dashes: int = 0,
        bypass_slew: bool = False,
        boundary_visible: bool = False,
        dt: float = settings.SIM_DT_SEC,
        active_turn_dir: int = 0,
        road_surface_visible: bool = True,
        is_live_rc: bool = False,
        in_committed_turn: bool = False,
    ) -> StateMachineOutput:
        """Evaluate stability, K-turn counter-steer recovery, anti-loop escalation, and off-mat SAFE_STOP.

        input: raw_wheel_pct (float), raw_speed_pct (float), lateral_error (float), lane_detected (bool), using_turn_memory (bool), near_border_proximity (float), last_known_lane_side (float), is_off_track (bool), off_track_side (float), near_slope (float), far_slope (float), curvature (float), num_dashes (int), bypass_slew (bool), boundary_visible (bool), dt (float), active_turn_dir (int), road_surface_visible (bool), is_live_rc (bool), in_committed_turn (bool)
        output: StateMachineOutput containing safe filtered steering, speed, allow_reverse, and active state
        """
        safe_dt = self._clamp(dt, settings.PID_MIN_DT_SEC, settings.PID_MAX_DT_SEC)
        self._sim_clock_sec += safe_dt

        # Latched SAFE_STOP after repeated off-mat recovery failures holds zero throttle until explicit reset()
        if self._state == settings.DRIVE_STATE_SAFE_STOP:
            self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER
            return StateMachineOutput(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.SPEED_PERCENT_MIN,
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_SAFE_STOP,
            )

        clamped_raw_wheel = self._clamp(
            raw_wheel_pct,
            settings.WHEEL_PERCENT_MIN,
            settings.WHEEL_PERCENT_MAX,
        )
        clamped_raw_speed = self._clamp(
            raw_speed_pct,
            settings.SPEED_PERCENT_MIN,
            settings.SPEED_PERCENT_MAX,
        )

        # Remember active turn direction while driving forward for K-turn counter-steering
        if self._state in (settings.DRIVE_STATE_NORMAL, settings.DRIVE_STATE_STABILIZE):
            if active_turn_dir > 0:
                self._last_turn_dir = 1
            elif active_turn_dir < 0:
                self._last_turn_dir = -1

        # Update road-side memory for counter-steering during reverse recovery
        if abs(off_track_side) > settings.EPSILON_SAFE_DIV:
            # Positive CTE means car drifted right -> road centerline is to the LEFT (-1)
            self._last_road_side = -1.0 if off_track_side > 0.0 else 1.0
        elif lane_detected and abs(lateral_error) > settings.LANE_SIDE_DEADBAND:
            self._last_road_side = 1.0 if lateral_error > 0.0 else -1.0
        elif abs(last_known_lane_side) > settings.EPSILON_SAFE_DIV:
            self._last_road_side = 1.0 if last_known_lane_side > 0.0 else -1.0

        # Track oscillation from raw steering command sign reversals
        if self._prev_raw_wheel is not None:
            self._steer_deltas.append(clamped_raw_wheel - self._prev_raw_wheel)
        self._prev_raw_wheel = clamped_raw_wheel
        oscillating = self._is_oscillating()

        border_critical = (
            abs(lateral_error) >= settings.STABILIZE_LATERAL_ERROR_THRESHOLD
            or near_border_proximity >= settings.STABILIZE_BORDER_PROXIMITY_THRESHOLD
        )
        needs_corner_authority = (
            abs(far_slope) >= settings.CORNER_FULL_AUTHORITY_SLOPE_RAD
            or abs(near_slope) >= settings.CORNER_FULL_AUTHORITY_SLOPE_RAD
            or abs(curvature) >= settings.CORNER_FULL_AUTHORITY_CURVATURE
            or abs(lateral_error) >= settings.CORNER_FULL_AUTHORITY_ERROR
        )

        # Update off-track & complete track-loss streaks (Tier 3 only when BOTH dashes and border vanish)
        if self._reverse_cooldown_frames > 0 and self._state not in (
            settings.DRIVE_STATE_RECOVERY_REVERSE,
            settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
        ):
            self._reverse_cooldown_frames -= 1

        if is_off_track:
            self._off_track_streak += 1
        else:
            self._off_track_streak = 0

        if not lane_detected and not using_turn_memory and not boundary_visible:
            self._lost_lane_streak += 1
        else:
            self._lost_lane_streak = 0

        # Check trigger into RECOVERY_REVERSE (off-track) or SHORT_REVERSE_REACQUIRE (complete loss)
        if self._state in (settings.DRIVE_STATE_NORMAL, settings.DRIVE_STATE_STABILIZE):
            off_track_trigger = (
                self._auto_recovery_enabled
                and self._off_track_streak >= settings.OFF_TRACK_TRIGGER_FRAMES
            )
            lost_dashes_trigger = (
                self._auto_recovery_enabled
                and self._reverse_cooldown_frames == 0
                and self._lost_lane_streak >= settings.LOST_LANE_TRIGGER_FRAMES
            )
            blind_stop_trigger = (
                self._reverse_cooldown_frames == 0
                and not is_off_track
                and clamped_raw_speed <= settings.BLIND_STOP_REVERSE_SPEED_THRESHOLD_PCT
                and self._lost_lane_streak >= settings.BLIND_STOP_REVERSE_TRIGGER_FRAMES
            )
            if off_track_trigger or lost_dashes_trigger or blind_stop_trigger:
                if (
                    not road_surface_visible
                    and self._consecutive_off_mat_recoveries >= settings.RECOVERY_MAX_CONSECUTIVE_OFF_MAT
                ):
                    return self._enter_safe_stop()
                if self._recovery_retries < settings.RECOVERY_MAX_RETRIES:
                    target_state = (
                        settings.DRIVE_STATE_RECOVERY_REVERSE
                        if off_track_trigger
                        else settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE
                    )
                    self._begin_recovery(
                        target_state=target_state,
                        active_turn_dir=active_turn_dir,
                        off_track_side=off_track_side,
                    )

        # Execute active state behavior
        if self._state == settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE:
            return self._step_short_reverse_reacquire(
                lane_detected=lane_detected,
                num_dashes=num_dashes,
                lateral_error=lateral_error,
                is_off_track=is_off_track,
                boundary_visible=boundary_visible,
                dt=safe_dt,
                road_surface_visible=road_surface_visible,
                is_live_rc=is_live_rc,
            )

        if self._state == settings.DRIVE_STATE_RECOVERY_REVERSE:
            return self._step_recovery_reverse(
                lane_detected=lane_detected,
                is_off_track=is_off_track,
                lateral_error=lateral_error,
                near_slope=near_slope,
                num_dashes=num_dashes,
                boundary_visible=boundary_visible,
                dt=safe_dt,
                road_surface_visible=road_surface_visible,
                is_live_rc=is_live_rc,
            )

        if self._state == settings.DRIVE_STATE_REACQUIRE:
            return self._step_reacquire(
                raw_wheel_pct=clamped_raw_wheel,
                raw_speed_pct=clamped_raw_speed,
                lane_detected=lane_detected,
                is_off_track=is_off_track,
                lateral_error=lateral_error,
                boundary_visible=boundary_visible,
                dt=safe_dt,
                road_surface_visible=road_surface_visible,
                is_live_rc=is_live_rc,
            )

        # Never let STABILIZE interrupt or dampen an active committed turn or urgent full-lock corner
        turn_protected = bypass_slew or in_committed_turn
        if self._state == settings.DRIVE_STATE_STABILIZE and turn_protected and not is_off_track:
            self._state = settings.DRIVE_STATE_NORMAL
            self._steady_frames = 0

        if self._state == settings.DRIVE_STATE_STABILIZE:
            return self._step_stabilize(
                raw_wheel_pct=clamped_raw_wheel,
                raw_speed_pct=clamped_raw_speed,
                lateral_error=lateral_error,
                lane_detected=lane_detected,
                oscillating=oscillating,
                border_critical=border_critical,
                is_off_track=is_off_track,
            )

        # NORMAL_DRIVE: never interrupt active committed turns or turn-queue execution with STABILIZE crawl
        if (oscillating or border_critical) and not turn_protected:
            self._state = settings.DRIVE_STATE_STABILIZE
            self._steady_frames = 0
            return self._step_stabilize(
                raw_wheel_pct=clamped_raw_wheel,
                raw_speed_pct=clamped_raw_speed,
                lateral_error=lateral_error,
                lane_detected=lane_detected,
                oscillating=oscillating,
                border_critical=border_critical,
                is_off_track=is_off_track,
            )

        # If max recovery retries were exhausted while still off-track/lost, hold safe stop
        if (
            self._recovery_retries >= settings.RECOVERY_MAX_RETRIES
            and (is_off_track or (not lane_detected and not using_turn_memory))
        ):
            if not road_surface_visible and not boundary_visible:
                return self._enter_safe_stop()
            self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER
            return StateMachineOutput(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.LOST_LANE_SPEED_PCT,
                allow_reverse=False,
                drive_state=self._state,
            )

        if lane_detected and not is_off_track:
            self._recovery_retries = 0
            if road_surface_visible:
                self._consecutive_off_mat_recoveries = 0

        # Instant zero-lag full lock when TURN_MEMORY_ACTIVE or sharp 90-deg turn demands bypass
        if bypass_slew:
            self._last_wheel_pct = clamped_raw_wheel
            wheel = clamped_raw_wheel
        else:
            active_slew = (
                settings.STEERING_CORNER_SLEW_PER_STEP_PCT
                if needs_corner_authority
                else settings.STEERING_MAX_SLEW_PER_STEP_PCT
            )
            wheel = self._apply_slew_limit(clamped_raw_wheel, active_slew)
        speed = clamped_raw_speed
        if self._ramp_frames_remaining > 0:
            progress = 1.0 - (
                float(self._ramp_frames_remaining) / float(settings.SPEED_RAMP_UP_FRAMES)
            )
            ramp_factor = settings.SPEED_RAMP_MIN_FACTOR + (
                1.0 - settings.SPEED_RAMP_MIN_FACTOR
            ) * progress
            speed = min(speed, speed * ramp_factor)
            self._ramp_frames_remaining -= 1

        return StateMachineOutput(
            wheel_pct=wheel,
            speed_pct=self._clamp(speed, settings.SPEED_PERCENT_MIN, settings.SPEED_PERCENT_MAX),
            allow_reverse=False,
            drive_state=settings.DRIVE_STATE_NORMAL,
        )

    def _begin_recovery(
        self,
        target_state: str,
        active_turn_dir: int,
        off_track_side: float = 0.0,
    ) -> None:
        """Record recovery trigger timestamp, compute anti-loop escalation, and latch K-turn direction.

        input: target_state (str) reverse recovery state name, active_turn_dir (int) current turn direction, off_track_side (float) optional signed simulator CTE
        output: None
        """
        cutoff = self._sim_clock_sec - settings.RECOVERY_LOOP_WINDOW_SEC
        while self._recovery_timestamps and self._recovery_timestamps[0] < cutoff:
            self._recovery_timestamps.popleft()
        prior_count = len(self._recovery_timestamps)
        self._escalation_mult = min(
            settings.RECOVERY_MAX_ESCALATION_MULTIPLIER,
            settings.RECOVERY_ESCALATION_FACTOR ** prior_count,
        )
        self._recovery_timestamps.append(self._sim_clock_sec)

        if abs(off_track_side) > settings.EPSILON_SAFE_DIV:
            # Ground-truth off-track side: >0 (right of track) -> road is LEFT (-1); <0 (left) -> road is RIGHT (+1)
            self._recovery_turn_dir = -1 if off_track_side > 0.0 else 1
        elif active_turn_dir != 0:
            self._recovery_turn_dir = 1 if active_turn_dir > 0 else -1
        elif self._last_turn_dir != 0:
            self._recovery_turn_dir = self._last_turn_dir
        elif self._last_road_side > 0.0:
            self._recovery_turn_dir = 1
        elif self._last_road_side < 0.0:
            self._recovery_turn_dir = -1
        else:
            self._recovery_turn_dir = 0

        self._state = target_state
        self._reverse_frames = 0
        self._reverse_elapsed_sec = 0.0
        self._reentry_elapsed_sec = 0.0
        self._reacquire_confirm_streak = 0
        self._steady_frames = 0
        self._steer_deltas.clear()
        self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER

    def _enter_safe_stop(self) -> StateMachineOutput:
        """Latch SAFE_STOP state with neutral steering and zero throttle after repeated off-mat failures.

        input: none
        output: StateMachineOutput holding centered wheels and 0% speed in DRIVE_STATE_SAFE_STOP
        """
        self._state = settings.DRIVE_STATE_SAFE_STOP
        self._reverse_frames = 0
        self._reacquire_frames = 0
        self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER
        return StateMachineOutput(
            wheel_pct=settings.WHEEL_PERCENT_CENTER,
            speed_pct=settings.SPEED_PERCENT_MIN,
            allow_reverse=False,
            drive_state=settings.DRIVE_STATE_SAFE_STOP,
        )

    def _counter_steer_wheel(self, is_live_rc: bool) -> float:
        """Compute opposite counter-steer wheel percentage for Ackermann reverse nose rotation.

        input: is_live_rc (bool) True when running on physical RC hardware requiring 100% full-lock counter-steer
        output: float wheel percentage in [WHEEL_PERCENT_MIN, WHEEL_PERCENT_MAX]
        """
        turn_dir = self._recovery_turn_dir
        if turn_dir == 0:
            if self._last_road_side > 0.0:
                turn_dir = 1
            elif self._last_road_side < 0.0:
                turn_dir = -1

        if is_live_rc:
            if turn_dir > 0:
                target = settings.WHEEL_PERCENT_MIN
            elif turn_dir < 0:
                target = settings.WHEEL_PERCENT_MAX
            else:
                target = settings.WHEEL_PERCENT_CENTER
            self._last_wheel_pct = target
            return target

        if turn_dir > 0:
            target = settings.WHEEL_PERCENT_CENTER - settings.RECOVERY_COUNTER_STEER_OFFSET_PCT
        elif turn_dir < 0:
            target = settings.WHEEL_PERCENT_CENTER + settings.RECOVERY_COUNTER_STEER_OFFSET_PCT
        else:
            target = settings.WHEEL_PERCENT_CENTER
        return self._apply_slew_limit(target, settings.STEERING_CORNER_SLEW_PER_STEP_PCT)

    def _step_stabilize(
        self,
        raw_wheel_pct: float,
        raw_speed_pct: float,
        lateral_error: float,
        lane_detected: bool,
        oscillating: bool,
        border_critical: bool,
        is_off_track: bool,
    ) -> StateMachineOutput:
        """Apply damped re-centering crawl until sustained calm lock is restored.

        Description:
            Reduces speed to ``STABILIZE_SPEED_PCT``, applies extra EMA
            smoothing and tighter steering slew limit, and transitions back to
            ``NORMAL_DRIVE`` with speed ramp-up after steady frames accumulate.

        Args:
            raw_wheel_pct (float): Desired PID steering percentage.
            raw_speed_pct (float): Desired adaptive speed percentage.
            lateral_error (float): Normalized lateral offset.
            lane_detected (bool): Active lane detection flag.
            oscillating (bool): Current oscillation flag.
            border_critical (bool): Current border-proximity warning flag.
            is_off_track (bool): Simulator off-track status.

        Returns:
            StateMachineOutput: Damped crawl steering and speed command.
        """
        # Only apply heavy steering EMA/slew damping when actively oscillating;
        # if near a road border without oscillation, keep full inward steering authority
        # so the car never understeers off the outside of a corner!
        if oscillating:
            alpha = settings.STEERING_STABILIZE_EMA_ALPHA
            ema_wheel = (1.0 - alpha) * self._last_wheel_pct + alpha * raw_wheel_pct
            wheel = self._apply_slew_limit(
                ema_wheel,
                settings.STEERING_STABILIZE_SLEW_PER_STEP_PCT,
            )
        else:
            wheel = self._apply_slew_limit(
                raw_wheel_pct,
                settings.STEERING_CORNER_SLEW_PER_STEP_PCT,
            )
        speed = min(raw_speed_pct, settings.STABILIZE_SPEED_PCT)

        is_steady = (
            lane_detected
            and not is_off_track
            and not oscillating
            and not border_critical
            and abs(lateral_error) <= settings.STABILIZE_EXIT_ERROR_THRESHOLD
        )
        if is_steady:
            self._steady_frames += 1
        else:
            self._steady_frames = 0

        if self._steady_frames >= settings.STABILIZE_STEADY_FRAMES_REQUIRED:
            self._state = settings.DRIVE_STATE_NORMAL
            self._steady_frames = 0
            self._ramp_frames_remaining = settings.SPEED_RAMP_UP_FRAMES

        return StateMachineOutput(
            wheel_pct=wheel,
            speed_pct=self._clamp(speed, settings.SPEED_PERCENT_MIN, settings.SPEED_PERCENT_MAX),
            allow_reverse=False,
            drive_state=settings.DRIVE_STATE_STABILIZE,
        )

    def _step_short_reverse_reacquire(
        self,
        lane_detected: bool,
        num_dashes: int,
        lateral_error: float,
        is_off_track: bool,
        boundary_visible: bool = False,
        dt: float = settings.SIM_DT_SEC,
        road_surface_visible: bool = True,
        is_live_rc: bool = False,
    ) -> StateMachineOutput:
        """Pause briefly then execute counter-steer K-turn reverse until road and dashes reacquire.

        input: lane_detected (bool), num_dashes (int), lateral_error (float), is_off_track (bool), boundary_visible (bool), dt (float), road_surface_visible (bool), is_live_rc (bool)
        output: StateMachineOutput commanding brief pause, counter-steer reverse, forward re-entry, or SAFE_STOP
        """
        self._reverse_frames += 1

        if is_live_rc:
            # Brief 1-2 tick pause before reversing to arrest forward inertia cleanly
            if self._reverse_frames <= settings.SHORT_REVERSE_PAUSE_FRAMES:
                return StateMachineOutput(
                    wheel_pct=settings.WHEEL_PERCENT_CENTER,
                    speed_pct=settings.SPEED_PERCENT_MIN,
                    allow_reverse=False,
                    drive_state=settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
                )

            self._reverse_elapsed_sec += dt
            wheel = self._counter_steer_wheel(is_live_rc=True)
            min_rev_sec = self.active_min_reverse_sec
            max_rev_sec = self.active_max_reverse_sec

            aligned_reacquire = (
                road_surface_visible
                and lane_detected
                and not is_off_track
                and num_dashes >= settings.SHORT_REVERSE_MIN_DASHES_EXIT
                and abs(lateral_error) <= settings.RECOVERY_EXIT_MAX_LATERAL_ERROR
            )
            if self._reverse_elapsed_sec >= min_rev_sec:
                if aligned_reacquire:
                    self._reacquire_confirm_streak += 1
                else:
                    self._reacquire_confirm_streak = 0

            confirmed_reacquire = (
                self._reverse_elapsed_sec >= min_rev_sec
                and self._reacquire_confirm_streak >= settings.RECOVERY_REACQUIRE_CONFIRM_FRAMES
            )
            timed_out = self._reverse_elapsed_sec >= max_rev_sec

            if confirmed_reacquire or timed_out:
                if not road_surface_visible and not lane_detected and not boundary_visible:
                    self._consecutive_off_mat_recoveries += 1
                    self._recovery_retries += 1
                    if self._consecutive_off_mat_recoveries >= settings.RECOVERY_MAX_CONSECUTIVE_OFF_MAT:
                        return self._enter_safe_stop()
                elif road_surface_visible:
                    self._consecutive_off_mat_recoveries = 0
                elif timed_out:
                    self._recovery_retries += 1

                self._state = settings.DRIVE_STATE_REACQUIRE
                self._reacquire_frames = 0
                self._reentry_elapsed_sec = 0.0
                self._reverse_frames = 0
                self._reacquire_confirm_streak = 0
                self._steady_frames = 0
                return StateMachineOutput(
                    wheel_pct=settings.WHEEL_PERCENT_CENTER,
                    speed_pct=settings.SPEED_PERCENT_MIN,
                    allow_reverse=False,
                    drive_state=settings.DRIVE_STATE_REACQUIRE,
                )

            return StateMachineOutput(
                wheel_pct=wheel,
                speed_pct=settings.REAL_RECOVERY_REVERSE_SPEED_PCT,
                allow_reverse=True,
                drive_state=settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
            )

        # Simulator / offline immediate auto-exit once >= 2 valid dashes OR solid border reappear cleanly
        dashes_reacquired = (
            lane_detected
            and not is_off_track
            and num_dashes >= settings.SHORT_REVERSE_MIN_DASHES_EXIT
            and abs(lateral_error) <= settings.SHORT_REVERSE_EXIT_MAX_LATERAL
        )
        border_reacquired = (
            boundary_visible
            and not is_off_track
            and self._reverse_frames > settings.SHORT_REVERSE_PAUSE_FRAMES
        )
        if dashes_reacquired or border_reacquired:
            self._state = settings.DRIVE_STATE_NORMAL
            self._reverse_frames = 0
            self._lost_lane_streak = 0
            self._recovery_retries = 0
            self._consecutive_off_mat_recoveries = 0
            self._reverse_cooldown_frames = settings.REVERSE_ANTI_OSCILLATION_COOLDOWN_FRAMES
            self._ramp_frames_remaining = settings.SPEED_RAMP_UP_FRAMES
            return StateMachineOutput(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.REACQUIRE_SPEED_PCT,
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_NORMAL,
            )

        if self._reverse_frames <= settings.SHORT_REVERSE_PAUSE_FRAMES:
            return StateMachineOutput(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.SPEED_PERCENT_MIN,
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
            )

        wheel = self._counter_steer_wheel(is_live_rc=False)
        if self._reverse_frames >= (
            settings.SHORT_REVERSE_PAUSE_FRAMES + settings.SHORT_REVERSE_MAX_FRAMES
        ):
            self._recovery_retries += 1
            if not road_surface_visible and not lane_detected and not boundary_visible:
                self._consecutive_off_mat_recoveries += 1
                if self._consecutive_off_mat_recoveries >= settings.RECOVERY_MAX_CONSECUTIVE_OFF_MAT:
                    return self._enter_safe_stop()
            self._state = settings.DRIVE_STATE_REACQUIRE
            self._reacquire_frames = 0
            self._reentry_elapsed_sec = 0.0
            self._reverse_frames = 0
            return StateMachineOutput(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.SPEED_PERCENT_MIN,
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_REACQUIRE,
            )

        return StateMachineOutput(
            wheel_pct=wheel,
            speed_pct=settings.RECOVERY_REVERSE_SPEED_PCT,
            allow_reverse=True,
            drive_state=settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
        )

    def _step_recovery_reverse(
        self,
        lane_detected: bool,
        is_off_track: bool,
        lateral_error: float = 0.0,
        near_slope: float = 0.0,
        num_dashes: int = 0,
        boundary_visible: bool = False,
        dt: float = settings.SIM_DT_SEC,
        road_surface_visible: bool = True,
        is_live_rc: bool = False,
    ) -> StateMachineOutput:
        """Execute bounded counter-steering reverse to swing nose back toward the road corridor.

        input: lane_detected (bool), is_off_track (bool), lateral_error (float), near_slope (float), num_dashes (int), boundary_visible (bool), dt (float), road_surface_visible (bool), is_live_rc (bool)
        output: StateMachineOutput commanding counter-steer reverse, forward re-entry, or SAFE_STOP
        """
        self._reverse_frames += 1
        self._reverse_elapsed_sec += dt
        wheel = self._counter_steer_wheel(is_live_rc=is_live_rc)

        if is_live_rc:
            min_rev_sec = self.active_min_reverse_sec
            max_rev_sec = self.active_max_reverse_sec
            aligned_reacquire = (
                road_surface_visible
                and lane_detected
                and not is_off_track
                and num_dashes >= settings.SHORT_REVERSE_MIN_DASHES_EXIT
                and abs(lateral_error) <= settings.RECOVERY_EXIT_MAX_LATERAL_ERROR
            )
            if self._reverse_elapsed_sec >= min_rev_sec:
                if aligned_reacquire:
                    self._reacquire_confirm_streak += 1
                else:
                    self._reacquire_confirm_streak = 0
            reentered = (
                self._reverse_elapsed_sec >= min_rev_sec
                and self._reacquire_confirm_streak >= settings.RECOVERY_REACQUIRE_CONFIRM_FRAMES
            )
            timed_out = self._reverse_elapsed_sec >= max_rev_sec
        else:
            heading_aligned = (
                abs(lateral_error) <= settings.RECOVERY_EXIT_MAX_LATERAL_ERROR
                and abs(near_slope) <= settings.RECOVERY_EXIT_MAX_HEADING_RAD
            )
            reentered = (
                self._reverse_frames >= settings.RECOVERY_MIN_REVERSE_FRAMES
                and not is_off_track
                and lane_detected
                and heading_aligned
            )
            timed_out = self._reverse_frames >= settings.RECOVERY_MAX_REVERSE_FRAMES

        if reentered or timed_out:
            if not road_surface_visible and not lane_detected and not boundary_visible:
                self._consecutive_off_mat_recoveries += 1
                self._recovery_retries += 1
                if self._consecutive_off_mat_recoveries >= settings.RECOVERY_MAX_CONSECUTIVE_OFF_MAT:
                    return self._enter_safe_stop()
            elif timed_out and (is_off_track or not lane_detected):
                self._recovery_retries += 1
            elif road_surface_visible:
                self._consecutive_off_mat_recoveries = 0

            self._state = settings.DRIVE_STATE_REACQUIRE
            self._reacquire_frames = 0
            self._reentry_elapsed_sec = 0.0
            self._reverse_frames = 0
            self._reacquire_confirm_streak = 0
            self._steady_frames = 0
            return StateMachineOutput(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.SPEED_PERCENT_MIN,
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_REACQUIRE,
            )

        rev_spd = (
            settings.REAL_RECOVERY_REVERSE_SPEED_PCT
            if is_live_rc
            else settings.RECOVERY_REVERSE_SPEED_PCT
        )
        return StateMachineOutput(
            wheel_pct=wheel,
            speed_pct=rev_spd,
            allow_reverse=True,
            drive_state=settings.DRIVE_STATE_RECOVERY_REVERSE,
        )

    def _step_reacquire(
        self,
        raw_wheel_pct: float,
        raw_speed_pct: float,
        lane_detected: bool,
        is_off_track: bool,
        lateral_error: float = 0.0,
        boundary_visible: bool = False,
        dt: float = settings.SIM_DT_SEC,
        road_surface_visible: bool = True,
        is_live_rc: bool = False,
    ) -> StateMachineOutput:
        """Pause briefly after reversing, execute committed full-lock forward re-entry, and resume drive.

        input: raw_wheel_pct (float), raw_speed_pct (float), lane_detected (bool), is_off_track (bool), lateral_error (float), boundary_visible (bool), dt (float), road_surface_visible (bool), is_live_rc (bool)
        output: StateMachineOutput commanding pause, committed K-turn forward re-entry, NORMAL_DRIVE, or SAFE_STOP
        """
        self._reacquire_frames += 1

        if is_live_rc:
            if self._recovery_turn_dir > 0:
                reentry_wheel = settings.WHEEL_PERCENT_MAX
            elif self._recovery_turn_dir < 0:
                reentry_wheel = settings.WHEEL_PERCENT_MIN
            else:
                reentry_wheel = raw_wheel_pct

            # Arrest reverse momentum cleanly before creeping forward
            if self._reacquire_frames <= settings.REACQUIRE_PAUSE_FRAMES:
                self._last_wheel_pct = reentry_wheel
                return StateMachineOutput(
                    wheel_pct=reentry_wheel,
                    speed_pct=settings.SPEED_PERCENT_MIN,
                    allow_reverse=False,
                    drive_state=settings.DRIVE_STATE_REACQUIRE,
                )

            self._reentry_elapsed_sec += dt
            centered_on_road = (
                road_surface_visible
                and lane_detected
                and not is_off_track
                and abs(lateral_error) <= settings.STABILIZE_EXIT_ERROR_THRESHOLD
            )
            if centered_on_road:
                self._steady_frames += 1
            else:
                self._steady_frames = 0

            if self._steady_frames >= settings.RECOVERY_REACQUIRE_CONFIRM_FRAMES:
                self._state = settings.DRIVE_STATE_NORMAL
                self._steady_frames = 0
                self._recovery_retries = 0
                self._consecutive_off_mat_recoveries = 0
                self._ramp_frames_remaining = settings.SPEED_RAMP_UP_FRAMES
                self._last_wheel_pct = raw_wheel_pct
                return StateMachineOutput(
                    wheel_pct=raw_wheel_pct,
                    speed_pct=min(raw_speed_pct, settings.RECOVERY_KTURN_REENTRY_SPEED_PCT),
                    allow_reverse=False,
                    drive_state=settings.DRIVE_STATE_NORMAL,
                )

            if self._reentry_elapsed_sec <= settings.RECOVERY_KTURN_REENTRY_SEC:
                self._last_wheel_pct = reentry_wheel
                return StateMachineOutput(
                    wheel_pct=reentry_wheel,
                    speed_pct=settings.RECOVERY_KTURN_REENTRY_SPEED_PCT,
                    allow_reverse=False,
                    drive_state=settings.DRIVE_STATE_REACQUIRE,
                )

            # Committed K-turn re-entry window finished: resume if road visible, else escalate or SAFE_STOP
            self._reacquire_frames = 0
            self._reentry_elapsed_sec = 0.0
            if not road_surface_visible and not lane_detected and not boundary_visible:
                if self._consecutive_off_mat_recoveries >= settings.RECOVERY_MAX_CONSECUTIVE_OFF_MAT:
                    return self._enter_safe_stop()
                if self._auto_recovery_enabled:
                    target_state = (
                        settings.DRIVE_STATE_RECOVERY_REVERSE
                        if is_off_track
                        else settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE
                    )
                    self._begin_recovery(
                        target_state=target_state,
                        active_turn_dir=self._recovery_turn_dir,
                    )
                    return StateMachineOutput(
                        wheel_pct=settings.WHEEL_PERCENT_CENTER,
                        speed_pct=settings.SPEED_PERCENT_MIN,
                        allow_reverse=False,
                        drive_state=target_state,
                    )
                return self._enter_safe_stop()

            self._state = settings.DRIVE_STATE_NORMAL
            self._ramp_frames_remaining = settings.SPEED_RAMP_UP_FRAMES
            if road_surface_visible:
                self._consecutive_off_mat_recoveries = 0
            self._last_wheel_pct = raw_wheel_pct
            return StateMachineOutput(
                wheel_pct=raw_wheel_pct,
                speed_pct=min(
                    settings.RECOVERY_KTURN_REENTRY_SPEED_PCT,
                    raw_speed_pct if raw_speed_pct > 0.0 else settings.RECOVERY_KTURN_REENTRY_SPEED_PCT,
                ),
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_NORMAL,
            )

        # Simulator / non-live-RC reacquire behavior
        if not is_off_track and lane_detected:
            desired_wheel = raw_wheel_pct
        elif self._last_road_side < 0.0:
            desired_wheel = settings.WHEEL_PERCENT_CENTER - settings.RECOVERY_REENTRY_STEER_OFFSET_PCT
        elif self._last_road_side > 0.0:
            desired_wheel = settings.WHEEL_PERCENT_CENTER + settings.RECOVERY_REENTRY_STEER_OFFSET_PCT
        else:
            desired_wheel = raw_wheel_pct

        wheel = self._apply_slew_limit(
            desired_wheel,
            settings.STEERING_CORNER_SLEW_PER_STEP_PCT,
        )

        if self._reacquire_frames <= settings.REACQUIRE_PAUSE_FRAMES:
            return StateMachineOutput(
                wheel_pct=wheel,
                speed_pct=settings.SPEED_PERCENT_MIN,
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_REACQUIRE,
            )

        if lane_detected and not is_off_track:
            self._steady_frames += 1
        else:
            self._steady_frames = 0

        if self._steady_frames >= settings.REACQUIRE_STEADY_FRAMES:
            self._state = settings.DRIVE_STATE_NORMAL
            self._steady_frames = 0
            self._recovery_retries = 0
            self._consecutive_off_mat_recoveries = 0
            self._ramp_frames_remaining = settings.SPEED_RAMP_UP_FRAMES
            return StateMachineOutput(
                wheel_pct=wheel,
                speed_pct=min(raw_speed_pct, settings.REACQUIRE_SPEED_PCT),
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_NORMAL,
            )

        if self._reacquire_frames >= settings.REACQUIRE_MAX_FRAMES:
            if (
                not road_surface_visible
                and not lane_detected
                and not boundary_visible
                and self._consecutive_off_mat_recoveries >= settings.RECOVERY_MAX_CONSECUTIVE_OFF_MAT
            ):
                return self._enter_safe_stop()
            if (
                self._auto_recovery_enabled
                and self._recovery_retries < settings.RECOVERY_MAX_RETRIES
                and (is_off_track or not lane_detected)
            ):
                self._begin_recovery(
                    target_state=settings.DRIVE_STATE_RECOVERY_REVERSE,
                    active_turn_dir=self._recovery_turn_dir,
                )
            else:
                self._state = settings.DRIVE_STATE_NORMAL
                self._ramp_frames_remaining = settings.SPEED_RAMP_UP_FRAMES
            self._reacquire_frames = 0

        creep_speed = (
            min(raw_speed_pct, settings.REACQUIRE_SPEED_PCT)
            if raw_speed_pct > 0.0
            else settings.REACQUIRE_SPEED_PCT
        )
        if not lane_detected and self._recovery_retries >= settings.RECOVERY_MAX_RETRIES:
            creep_speed = settings.LOST_LANE_SPEED_PCT

        return StateMachineOutput(
            wheel_pct=wheel,
            speed_pct=self._clamp(creep_speed, settings.SPEED_PERCENT_MIN, settings.SPEED_PERCENT_MAX),
            allow_reverse=False,
            drive_state=settings.DRIVE_STATE_REACQUIRE,
        )

    def _is_oscillating(self) -> bool:
        """Detect rapid high-frequency left-right steering sign reversals.

        Description:
            Counts sign transitions between consecutive significant steering
            deltas inside the sliding window and returns True when reversals
            meet or exceed ``OSCILLATION_REVERSAL_THRESHOLD``.

        Args:
            None.

        Returns:
            bool: True when steering oscillation is detected.
        """
        reversals = 0
        last_sign = 0
        for delta in self._steer_deltas:
            if abs(delta) < settings.OSCILLATION_MIN_DELTA_PCT:
                continue
            sign = 1 if delta > 0.0 else -1
            if last_sign != 0 and sign != last_sign:
                reversals += 1
            last_sign = sign
        return reversals >= settings.OSCILLATION_REVERSAL_THRESHOLD

    def _apply_slew_limit(self, target_wheel: float, max_step: float) -> float:
        """Cap single-frame steering change to ``[-max_step, +max_step]``.

        Description:
            Prevents instantaneous full-left to full-right steering snaps that
            destabilize high-speed RC cars.

        Args:
            target_wheel (float): Desired steering percentage [0.0, 100.0].
            max_step (float): Maximum permitted change in percentage points.

        Returns:
            float: Slew-limited steering percentage clamped to [0.0, 100.0].
        """
        delta = self._clamp(target_wheel - self._last_wheel_pct, -max_step, max_step)
        limited = self._clamp(
            self._last_wheel_pct + delta,
            settings.WHEEL_PERCENT_MIN,
            settings.WHEEL_PERCENT_MAX,
        )
        self._last_wheel_pct = limited
        return limited

    @staticmethod
    def _clamp(value: float, lower: float, upper: float) -> float:
        """Clamp a floating-point value to inclusive bounds ``[lower, upper]``.

        Description:
            Lightweight internal clamping helper for steering and speed values.

        Args:
            value (float): Value to clamp.
            lower (float): Inclusive lower bound.
            upper (float): Inclusive upper bound.

        Returns:
            float: Clamped float.
        """
        return max(lower, min(upper, float(value)))
