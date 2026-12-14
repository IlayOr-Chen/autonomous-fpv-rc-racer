"""Autonomous Driving State Machine, Steering Slew Limiter & Anti-Oscillation Guard.

Description:
    Implements the deterministic 4-state autonomous driving supervisor:
      1. ``NORMAL_DRIVE``: High-speed autonomous racing with steering slew-rate limiting.
      2. ``STABILIZE``: Automatic anti-oscillation / border-proximity slow-down,
         heavy EMA steering damping, and smooth lane re-centering.
      3. ``RECOVERY_REVERSE``: Bounded, low-speed controlled reverse with
         counter-steering opposite to the exit direction when off-track or
         suffering sustained lane loss.
      4. ``REACQUIRE``: Brief settle and gentle speed ramp-up back into
         ``NORMAL_DRIVE`` once near-field lane markings are re-acquired.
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
        """Initialize state machine in ``NORMAL_DRIVE`` with clean history.

        Description:
            Pre-allocates fixed-size oscillation ring buffer and zeroes counters.

        Args:
            auto_recovery_enabled (bool): Enable or disable reverse recovery.

        Returns:
            None.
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
        """Reset state machine back to ``NORMAL_DRIVE`` and clear all temporal buffers.

        Description:
            Invoked on source switch, mode switch, emergency stop, or race reset.

        Args:
            None.

        Returns:
            None.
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
    ) -> StateMachineOutput:
        """Evaluate stability, off-track recovery, and Tier-3 reverse counter-steer transitions.

        input: raw_wheel_pct (float), raw_speed_pct (float), lateral_error (float), lane_detected (bool), using_turn_memory (bool), near_border_proximity (float), last_known_lane_side (float), is_off_track (bool), off_track_side (float), near_slope (float), far_slope (float), curvature (float), num_dashes (int), bypass_slew (bool), boundary_visible (bool)
        output: StateMachineOutput containing safe filtered steering, speed, allow_reverse, and active state
        """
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
            # If the car actually stalls/stops at 0% speed with ZERO road vision (no dashes, no turn memory, no wall),
            # execute a brisk short reverse automatically until track markings reappear instead of sitting dead!
            blind_stop_trigger = (
                self._reverse_cooldown_frames == 0
                and not is_off_track
                and clamped_raw_speed <= settings.BLIND_STOP_REVERSE_SPEED_THRESHOLD_PCT
                and self._lost_lane_streak >= settings.BLIND_STOP_REVERSE_TRIGGER_FRAMES
            )
            if (
                off_track_trigger or lost_dashes_trigger or blind_stop_trigger
            ) and self._recovery_retries < settings.RECOVERY_MAX_RETRIES:
                self._state = (
                    settings.DRIVE_STATE_RECOVERY_REVERSE
                    if off_track_trigger
                    else settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE
                )
                self._reverse_frames = 0
                self._steady_frames = 0
                self._steer_deltas.clear()
                self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER

        # Execute active state behavior
        if self._state == settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE:
            return self._step_short_reverse_reacquire(
                lane_detected=lane_detected,
                num_dashes=num_dashes,
                lateral_error=lateral_error,
                is_off_track=is_off_track,
                boundary_visible=boundary_visible,
            )

        if self._state == settings.DRIVE_STATE_RECOVERY_REVERSE:
            return self._step_recovery_reverse(
                lane_detected=lane_detected,
                is_off_track=is_off_track,
                lateral_error=lateral_error,
                near_slope=near_slope,
            )

        if self._state == settings.DRIVE_STATE_REACQUIRE:
            return self._step_reacquire(
                raw_wheel_pct=clamped_raw_wheel,
                raw_speed_pct=clamped_raw_speed,
                lane_detected=lane_detected,
                is_off_track=is_off_track,
            )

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

        # NORMAL_DRIVE: never trap active turn-queue full-lock execution inside STABILIZE crawl
        if (oscillating or border_critical) and not bypass_slew:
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
            self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER
            return StateMachineOutput(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.LOST_LANE_SPEED_PCT,
                allow_reverse=False,
                drive_state=self._state,
            )

        if lane_detected and not is_off_track:
            self._recovery_retries = 0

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
    ) -> StateMachineOutput:
        """Pause briefly then briskly reverse with counter-steer until dashes OR solid border reappear.

        input: lane_detected (bool), num_dashes (int), lateral_error (float), is_off_track (bool), boundary_visible (bool)
        output: StateMachineOutput commanding brief pause, counter-steer reverse, or immediate forward exit
        """
        self._reverse_frames += 1

        # Immediate auto-exit as soon as >= 2 valid dashes OR a solid road boundary reappears cleanly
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
            self._reverse_cooldown_frames = settings.REVERSE_ANTI_OSCILLATION_COOLDOWN_FRAMES
            self._ramp_frames_remaining = settings.SPEED_RAMP_UP_FRAMES
            return StateMachineOutput(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.REACQUIRE_SPEED_PCT,
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_NORMAL,
            )

        # Brief 1-2 tick pause before reversing to arrest forward inertia cleanly
        if self._reverse_frames <= settings.SHORT_REVERSE_PAUSE_FRAMES:
            return StateMachineOutput(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.SPEED_PERCENT_MIN,
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
            )

        # Counter-steer slightly aligned with last known road side so camera widens view onto track
        if self._last_road_side < 0.0:
            target_wheel = settings.WHEEL_PERCENT_CENTER + settings.RECOVERY_COUNTER_STEER_OFFSET_PCT
        elif self._last_road_side > 0.0:
            target_wheel = settings.WHEEL_PERCENT_CENTER - settings.RECOVERY_COUNTER_STEER_OFFSET_PCT
        else:
            target_wheel = settings.WHEEL_PERCENT_CENTER

        wheel = self._apply_slew_limit(
            target_wheel,
            settings.STEERING_CORNER_SLEW_PER_STEP_PCT,
        )

        # Bounded short-reverse timeout with retry counter prevents infinite forward/backward loops
        if self._reverse_frames >= (settings.SHORT_REVERSE_PAUSE_FRAMES + settings.SHORT_REVERSE_MAX_FRAMES):
            self._recovery_retries += 1
            self._state = settings.DRIVE_STATE_REACQUIRE
            self._reacquire_frames = 0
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
    ) -> StateMachineOutput:
        """Execute brisk bounded counter-steering reverse to swing nose back onto road.

        Description:
            Turns steering strongly toward the side the car drifted off so
            Ackermann reverse kinematics briskly rotate the front nose BACK
            toward the dashed center line. Transitions to ``REACQUIRE`` once
            back on-track with lane lock and aligned heading (preventing
            reverse/forward loops) or when ``RECOVERY_MAX_REVERSE_FRAMES`` expires.

        Args:
            lane_detected (bool): True if near-field lane markings are visible.
            is_off_track (bool): True if simulator reports car still off-track.
            lateral_error (float): Normalized cross-track error in [-1, 1].
            near_slope (float): Immediate near-field heading angle in radians.

        Returns:
            StateMachineOutput: Brisk counter-steer reverse command with ``allow_reverse=True``.
        """
        self._reverse_frames += 1

        # Ackermann reverse: steering RIGHT (>50%) while reversing swings nose LEFT toward road
        if self._last_road_side < 0.0:
            target_wheel = settings.WHEEL_PERCENT_CENTER + settings.RECOVERY_COUNTER_STEER_OFFSET_PCT
        elif self._last_road_side > 0.0:
            target_wheel = settings.WHEEL_PERCENT_CENTER - settings.RECOVERY_COUNTER_STEER_OFFSET_PCT
        else:
            target_wheel = settings.WHEEL_PERCENT_CENTER

        wheel = self._apply_slew_limit(
            target_wheel,
            settings.STEERING_CORNER_SLEW_PER_STEP_PCT,
        )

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
            if timed_out and (is_off_track or not lane_detected):
                self._recovery_retries += 1
            self._state = settings.DRIVE_STATE_REACQUIRE
            self._reacquire_frames = 0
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
            drive_state=settings.DRIVE_STATE_RECOVERY_REVERSE,
        )

    def _step_reacquire(
        self,
        raw_wheel_pct: float,
        raw_speed_pct: float,
        lane_detected: bool,
        is_off_track: bool,
    ) -> StateMachineOutput:
        """Pause briefly after reversing, steer smoothly onto center, and resume drive.

        Description:
            Holds zero throttle for ``REACQUIRE_PAUSE_FRAMES`` to arrest reverse
            momentum cleanly, then creeps forward at ``REACQUIRE_SPEED_PCT``
            while tracking back onto the yellow centerline before resuming
            ``NORMAL_DRIVE`` with a gentle speed ramp.

        Args:
            raw_wheel_pct (float): PID steering percentage toward lane center.
            raw_speed_pct (float): Adaptive speed percentage.
            lane_detected (bool): Active near-field lane lock flag.
            is_off_track (bool): Simulator off-track status.

        Returns:
            StateMachineOutput: Brief pause or gentle forward re-entry command.
        """
        self._reacquire_frames += 1

        # While still physically off-track or lane-lost, steer directly back toward the road;
        # once back on-track with lane lock, smoothly track the yellow centerline via PID.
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

        # Arrest reverse velocity cleanly before creeping forward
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
            self._ramp_frames_remaining = settings.SPEED_RAMP_UP_FRAMES
            return StateMachineOutput(
                wheel_pct=wheel,
                speed_pct=min(raw_speed_pct, settings.REACQUIRE_SPEED_PCT),
                allow_reverse=False,
                drive_state=settings.DRIVE_STATE_NORMAL,
            )

        # If forward re-entry still fails to return on-track after window expires, retry reverse or hold
        if self._reacquire_frames >= settings.REACQUIRE_MAX_FRAMES:
            if (
                self._auto_recovery_enabled
                and self._recovery_retries < settings.RECOVERY_MAX_RETRIES
                and (is_off_track or not lane_detected)
            ):
                self._state = settings.DRIVE_STATE_RECOVERY_REVERSE
                self._reverse_frames = 0
                self._last_wheel_pct = settings.WHEEL_PERCENT_CENTER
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
