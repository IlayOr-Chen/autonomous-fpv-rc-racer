"""Unified AutopilotController arbitrating Autonomous, Manual, and Emergency Stop.

Description:
    Combines ``PIDSteeringController``, ``AdaptiveSpeedController``, manual
    WASD/Arrow keyboard driving, mode switching, and latched Emergency Stop
    safety into a single controller driving any ``CarInterface`` backend.
"""

from typing import Optional

from src.config import TunableProfile, settings
from src.control.models import ControlCommand, ManualInputState
from src.control.pid_controller import PIDSteeringController
from src.control.speed_controller import AdaptiveSpeedController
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
    ) -> None:
        """Initialize steering PID, adaptive speed scheduler, and mode state.

        Description:
            Instantiates sub-controllers and sets the initial operating mode.

        Args:
            profile (Optional[TunableProfile]): Optional tuning profile.
            initial_mode (str): Starting control mode.

        Returns:
            None.
        """
        self._profile: TunableProfile = profile if profile is not None else TunableProfile()
        self._pid: PIDSteeringController = PIDSteeringController(self._profile)
        self._speed: AdaptiveSpeedController = AdaptiveSpeedController(self._profile)
        self._mode: str = initial_mode
        self._emergency_stopped: bool = initial_mode == settings.MODE_STOPPED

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

    def update_profile(self, profile: TunableProfile) -> None:
        """Propagate live parameter updates to steering PID and speed scheduler.

        Description:
            Allows Mission Control sidebar sliders to tune control behavior live.

        Args:
            profile (TunableProfile): Validated tuning profile.

        Returns:
            None.
        """
        self._profile = profile
        self._pid.update_profile(profile)
        self._speed.update_profile(profile)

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

    def compute_command(
        self,
        vision: Optional[VisionResult],
        dt: float,
        manual_input: Optional[ManualInputState] = None,
    ) -> ControlCommand:
        """Compute the active ``ControlCommand`` for the current frame tick.

        Description:
            Highest priority is Emergency Stop (returns neutral stop+center).
            In MANUAL mode, maps keyboard state (`WASD`/Arrows) to wheel and
            speed. In AUTONOMOUS mode, runs PID + feedforward steering and
            adaptive cornering speed strictly from ``vision``.

        Args:
            vision (Optional[VisionResult]): Latest vision pipeline result.
            dt (float): Elapsed step duration in seconds.
            manual_input (Optional[ManualInputState]): Active keyboard input.

        Returns:
            ControlCommand: Clamped wheel/speed command with diagnostic terms.
        """
        if self._emergency_stopped:
            return ControlCommand(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.SPEED_PERCENT_MIN,
                mode=settings.MODE_STOPPED,
                emergency_stop=True,
                allow_reverse=False,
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
            )

        wheel_pct, p_term, i_term, d_term, ff_term = self._pid.compute(
            lateral_error=vision.slope.lateral_error,
            curvature=vision.slope.curvature,
            dt=dt,
        )
        speed_pct = self._speed.compute(
            lateral_error=vision.slope.lateral_error,
            curvature=vision.slope.curvature,
            lane_detected=vision.tracking.detected,
            using_turn_memory=vision.tracking.using_turn_memory,
        )
        return ControlCommand(
            wheel_pct=wheel_pct,
            speed_pct=speed_pct,
            mode=settings.MODE_AUTONOMOUS,
            emergency_stop=False,
            allow_reverse=False,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            ff_term=ff_term,
        )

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
            speed_pct = settings.MANUAL_DRIVE_SPEED_PCT
        elif keys.backward and not keys.forward:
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
