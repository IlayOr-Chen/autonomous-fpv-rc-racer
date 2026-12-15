"""Interactive FPV racing simulator implementing the unified ``CarInterface``.

Description:
    Combines ``RacingTrack``, ``CarKinematics``, ``FPVSimulatorRenderer``, and
    selectable ``TrackTheme`` palettes behind the exact same ``CarInterface``
    contract used by the physical UDP RC car. Supports both Manual driving
    (WASD/Arrows) and Full Autonomous driving through the Vision + PID loop.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from src.config import settings
from src.hardware.car_interface import CarInterface
from src.simulation.fpv_renderer import FPVSimulatorRenderer
from src.simulation.kinematics import CarKinematics, CarTelemetryState
from src.simulation.themes import TrackTheme, get_theme
from src.simulation.track import RacingTrack


@dataclass(frozen=True)
class SimulationSnapshot:
    """Complete visual and telemetry output of one simulation tick.

    Description:
        Packages the rendered low-angle FPV camera image, the 2D top-down
        mini-map image, and the kinematic/race telemetry snapshot.

    Args:
        fpv_frame (np.ndarray): Simulated 640x480 BGR FPV camera image.
        minimap_frame (np.ndarray): Simulated 2D top-down BGR mini-map image.
        state (CarTelemetryState): Vehicle pose, lap count, timer, and off-track data.
    """

    fpv_frame: np.ndarray
    minimap_frame: np.ndarray
    state: CarTelemetryState


class SimCarInterface(CarInterface):
    """Pure-Python interactive FPV simulator conforming strictly to ``CarInterface``.

    Description:
        Allows the Mission Control GUI, automated benchmarks, and unit tests to
        drive a simulated RC car using the exact same ``send_control`` and
        ``emergency_stop`` API as ``RCCarDriver``, while dynamically switching
        between White Mat, Dark Asphalt, and High-Contrast Gray track themes.

    Args:
        theme_name (str): Initial visual theme from ``settings.SIM_AVAILABLE_THEMES``.
    """

    def __init__(
        self,
        theme_name: str = settings.SIM_THEME_WHITE_MAT,
        realistic_mode: bool = False,
        latency_ms: Optional[float] = None,
        enable_sensor_noise: Optional[bool] = None,
        noise_seed: int = settings.SIM_REALISTIC_RNG_SEED,
        real_mini_rc_mode: Optional[bool] = None,
    ) -> None:
        """Initialize track geometry, vehicle physics, renderer, theme, and optional Sim-to-Real / Mini-RC fidelity.

        input: theme_name (str), realistic_mode (bool), latency_ms (Optional[float]), enable_sensor_noise (Optional[bool]), noise_seed (int), real_mini_rc_mode (Optional[bool])
        output: None
        """
        self._theme: TrackTheme = get_theme(theme_name)
        self._real_mini_rc_mode: bool = (
            bool(real_mini_rc_mode)
            if real_mini_rc_mode is not None
            else (self._theme.name == settings.SIM_THEME_PINK_MINI_RC)
        )
        self._track: RacingTrack = RacingTrack(real_mini_rc_mode=self._real_mini_rc_mode)
        self._kinematics: CarKinematics = CarKinematics(
            self._track,
            real_mini_rc_mode=self._real_mini_rc_mode,
        )
        self._renderer: FPVSimulatorRenderer = FPVSimulatorRenderer(
            self._track,
            real_mini_rc_mode=self._real_mini_rc_mode,
        )
        self._connected: bool = False
        self._wheel_pct: float = settings.WHEEL_PERCENT_CENTER
        self._speed_pct: float = settings.SPEED_PERCENT_MIN
        self._explicit_latency_ms: Optional[float] = latency_ms
        self._explicit_sensor_noise: Optional[bool] = enable_sensor_noise
        self._realistic_mode: bool = bool(realistic_mode or self._real_mini_rc_mode)
        self._latency_ms: float = (
            max(0.0, float(latency_ms))
            if latency_ms is not None
            else (settings.SIM_REALISTIC_LATENCY_MS if self._realistic_mode else 0.0)
        )
        self._sensor_noise_enabled: bool = (
            bool(enable_sensor_noise)
            if enable_sensor_noise is not None
            else bool(realistic_mode)
        )
        self._noise_seed: int = int(noise_seed)
        self._rng: np.random.Generator = np.random.default_rng(self._noise_seed)
        self._delay_steps: int = max(
            0,
            int(round(self._latency_ms / (settings.MS_PER_SECOND * settings.SIM_DT_SEC))),
        )
        self._cmd_delay_queue: Deque[Tuple[float, float]] = deque()
        self._reset_delay_queue()
        self._trail: Deque[Tuple[float, float]] = deque(maxlen=settings.SIM_TRAIL_MAX_POINTS)
        self._record_trail_point()

    @property
    def real_mini_rc_mode(self) -> bool:
        """Return True when simulating the real-scale 4cm wheelbase Pink Track #4 mini-RC car.

        input: none
        output: boolean real mini-RC digital twin flag
        """
        return self._real_mini_rc_mode

    @property
    def realistic_mode(self) -> bool:
        """Return True if Sim-to-Real hardware latency and sensor noise mode is active.

        input: none
        output: boolean realistic fidelity flag
        """
        return self._realistic_mode

    @property
    def latency_ms(self) -> float:
        """Return simulated end-to-end actuation latency in milliseconds.

        input: none
        output: simulated latency in milliseconds
        """
        return self._latency_ms

    @property
    def is_connected(self) -> bool:
        """Return True while the simulator engine is active.

        Description:
            Implements ``CarInterface.is_connected``.

        Args:
            None.

        Returns:
            bool: Active connection flag.
        """
        return self._connected

    @property
    def theme(self) -> TrackTheme:
        """Return the currently active simulator ``TrackTheme``.

        Description:
            Allows GUI theme dropdowns and verification tests to inspect active colors.

        Args:
            None.

        Returns:
            TrackTheme: Active track color theme.
        """
        return self._theme

    @property
    def track(self) -> RacingTrack:
        """Return the underlying metric ``RacingTrack`` instance.

        Description:
            Exposes track perimeter and geometry queries for telemetry/tests.

        Args:
            None.

        Returns:
            RacingTrack: Active closed racing circuit.
        """
        return self._track

    def connect(self) -> None:
        """Activate the simulator engine cleanly.

        Description:
            Implements ``CarInterface.connect``.

        Args:
            None.

        Returns:
            None.
        """
        self._connected = True

    def disconnect(self) -> None:
        """Halt the simulated car and mark simulator inactive.

        Description:
            Implements ``CarInterface.disconnect``.

        Args:
            None.

        Returns:
            None.
        """
        self.emergency_stop()
        self._connected = False

    def send_control(
        self,
        wheel_pct: float,
        speed_pct: float,
        allow_reverse: bool = False,
    ) -> None:
        """Apply normalized steering and speed percentages to the simulated car.

        Description:
            Clamps inputs identically to ``RCCarDriver`` so simulator behavior
            mirrors physical hardware bounds faithfully.

        Args:
            wheel_pct (float): Steering percentage in [0.0, 100.0] (50% straight).
            speed_pct (float): Speed percentage in [0.0, 100.0] (or negative
                when ``allow_reverse=True`` in manual mode).
            allow_reverse (bool): Allow negative manual reverse throttle.

        Returns:
            None.
        """
        self._wheel_pct = max(
            settings.WHEEL_PERCENT_MIN,
            min(settings.WHEEL_PERCENT_MAX, float(wheel_pct)),
        )
        lower = (
            settings.SPEED_PERCENT_MIN_REVERSE
            if allow_reverse
            else settings.SPEED_PERCENT_MIN
        )
        self._speed_pct = max(lower, min(settings.SPEED_PERCENT_MAX, float(speed_pct)))

    def emergency_stop(self) -> None:
        """Immediately halt the simulated vehicle and center its steering.

        Description:
            Implements ``CarInterface.emergency_stop`` with zero-velocity arrest.

        Args:
            None.

        Returns:
            None.
        """
        self._wheel_pct = settings.WHEEL_PERCENT_CENTER
        self._speed_pct = settings.SPEED_PERCENT_MIN
        self._reset_delay_queue()
        self._kinematics.immediate_stop()

    def get_last_command(self) -> Tuple[float, float]:
        """Return the latest commanded ``(wheel_pct, speed_pct)`` pair.

        Description:
            Implements ``CarInterface.get_last_command``.

        Args:
            None.

        Returns:
            Tuple[float, float]: ``(wheel_pct, speed_pct)``.
        """
        return (self._wheel_pct, self._speed_pct)

    def set_theme(self, theme_name: str) -> None:
        """Switch the simulator track visual theme (and physical scale when toggling Real Mini-RC mode).

        input: theme_name (str) theme identifier from settings.SIM_GUI_THEMES
        output: None
        """
        new_theme = get_theme(theme_name)
        want_real_mini = new_theme.name == settings.SIM_THEME_PINK_MINI_RC
        self._theme = new_theme
        if want_real_mini != self._real_mini_rc_mode:
            self._real_mini_rc_mode = want_real_mini
            self._track = RacingTrack(real_mini_rc_mode=want_real_mini)
            self._kinematics = CarKinematics(self._track, real_mini_rc_mode=want_real_mini)
            self._renderer = FPVSimulatorRenderer(self._track, real_mini_rc_mode=want_real_mini)
            if self._explicit_latency_ms is None:
                self._latency_ms = settings.SIM_REALISTIC_LATENCY_MS if want_real_mini else 0.0
                self._delay_steps = max(
                    0,
                    int(round(self._latency_ms / (settings.MS_PER_SECOND * settings.SIM_DT_SEC))),
                )
            self._wheel_pct = settings.WHEEL_PERCENT_CENTER
            self._speed_pct = settings.SPEED_PERCENT_MIN
            self._reset_delay_queue()
            self._kinematics.reset()
            self._trail.clear()
            self._record_trail_point()

    def set_pose(self, x_m: float, y_m: float, yaw_rad: float) -> SimulationSnapshot:
        """Teleport the simulated vehicle to an explicit world pose and render.

        Description:
            Resets velocity to zero, clears breadcrumb trail, and returns the
            rendered FPV + mini-map snapshot at the requested pose (used for
            deterministic off-track recovery testing).

        Args:
            x_m (float): Target world x-coordinate in meters.
            y_m (float): Target world y-coordinate in meters.
            yaw_rad (float): Target heading angle in radians.

        Returns:
            SimulationSnapshot: Rendered FPV frame, mini-map, and telemetry.
        """
        self._wheel_pct = settings.WHEEL_PERCENT_CENTER
        self._speed_pct = settings.SPEED_PERCENT_MIN
        self._reset_delay_queue()
        self._kinematics.set_pose(x_m=x_m, y_m=y_m, yaw_rad=yaw_rad)
        self._trail.clear()
        self._record_trail_point()
        return self.render_snapshot()

    def reset(self) -> SimulationSnapshot:
        """Reset vehicle to start/finish line, clear timer/laps/trail, and render frame 0.

        Description:
            Prepares a fresh 60-second race run from rest.

        Args:
            None.

        Returns:
            SimulationSnapshot: Initial FPV frame, mini-map, and telemetry state.
        """
        self._wheel_pct = settings.WHEEL_PERCENT_CENTER
        self._speed_pct = settings.SPEED_PERCENT_MIN
        self._rng = np.random.default_rng(self._noise_seed)
        self._reset_delay_queue()
        self._kinematics.reset()
        self._trail.clear()
        self._record_trail_point()
        return self.render_snapshot()

    def step(self, dt: float = settings.SIM_DT_SEC) -> SimulationSnapshot:
        """Advance vehicle kinematics by ``dt`` and render FPV + 2D mini-map frames.

        Description:
            Executes one complete simulator tick using the active steering and
            throttle commands set via ``send_control()``.

        Args:
            dt (float): Time step duration in seconds (default 1/30 s).

        Returns:
            SimulationSnapshot: Updated FPV image, mini-map, and telemetry.
        """
        if self._delay_steps > 0:
            self._cmd_delay_queue.append((self._wheel_pct, self._speed_pct))
            applied_wheel, applied_speed = self._cmd_delay_queue.popleft()
        else:
            applied_wheel, applied_speed = self._wheel_pct, self._speed_pct

        state = self._kinematics.step(
            wheel_pct=applied_wheel,
            speed_pct=applied_speed,
            dt=dt,
            theme_name=self._theme.name,
        )
        self._trail.append((state.x_m, state.y_m))
        fpv = self._renderer.render_fpv(state, self._theme)
        if self._sensor_noise_enabled:
            fpv = self._apply_realistic_sensor_noise(fpv)
        minimap = self._renderer.render_minimap(state, self._theme, list(self._trail))
        return SimulationSnapshot(
            fpv_frame=fpv,
            minimap_frame=minimap,
            state=state,
        )

    def _reset_delay_queue(self) -> None:
        """Prefill the simulated command latency FIFO with neutral stop+center commands.

        input: none
        output: None
        """
        self._cmd_delay_queue.clear()
        for _ in range(self._delay_steps):
            self._cmd_delay_queue.append(
                (settings.WHEEL_PERCENT_CENTER, settings.SPEED_PERCENT_MIN)
            )

    def _apply_realistic_sensor_noise(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Apply reproducible indoor camera glare, Gaussian sensor noise, and micro-jitter.

        input: frame_bgr (np.ndarray) clean rendered simulator BGR image
        output: degraded BGR uint8 frame modeling real mini FPV camera conditions
        """
        h, w = frame_bgr.shape[:2]
        noisy = frame_bgr.astype(np.float32)

        # Subtle overhead ceiling glare ramp across upper-center mat region
        glare_row = np.linspace(
            settings.SIM_REALISTIC_GLARE_ALPHA * float(settings.BINARY_MASK_MAX_VAL),
            0.0,
            h,
            dtype=np.float32,
        )[:, None, None]
        noisy += glare_row

        # Per-pixel Gaussian sensor readout noise
        gauss = self._rng.normal(
            0.0,
            settings.SIM_REALISTIC_NOISE_STD,
            size=frame_bgr.shape,
        ).astype(np.float32)
        noisy = np.clip(noisy + gauss, 0.0, float(settings.BINARY_MASK_MAX_VAL)).astype(np.uint8)

        # Micro mechanical camera vibration jitter (+/- 1..2 px)
        max_jit = settings.SIM_REALISTIC_JITTER_MAX_PX
        if max_jit > 0:
            dx = int(self._rng.integers(-max_jit, max_jit + 1))
            dy = int(self._rng.integers(-max_jit, max_jit + 1))
            if dx != 0 or dy != 0:
                trans = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
                noisy = cv2.warpAffine(
                    noisy,
                    trans,
                    (w, h),
                    borderMode=cv2.BORDER_REPLICATE,
                )
        return noisy

    def render_snapshot(self) -> SimulationSnapshot:
        """Render the current pose without advancing simulation time.

        Description:
            Used while paused or immediately after ``reset()`` or ``set_theme()``.

        Args:
            None.

        Returns:
            SimulationSnapshot: Current FPV frame, mini-map, and telemetry state.
        """
        state = self._kinematics.snapshot(theme_name=self._theme.name)
        fpv = self._renderer.render_fpv(state, self._theme)
        minimap = self._renderer.render_minimap(state, self._theme, list(self._trail))
        return SimulationSnapshot(
            fpv_frame=fpv,
            minimap_frame=minimap,
            state=state,
        )

    def _record_trail_point(self) -> None:
        """Append the current vehicle pose to the mini-map breadcrumb trail.

        Description:
            Internal helper keeping trail initialization consistent on startup/reset.

        Args:
            None.

        Returns:
            None.
        """
        snap = self._kinematics.snapshot(theme_name=self._theme.name)
        self._trail.append((snap.x_m, snap.y_m))
