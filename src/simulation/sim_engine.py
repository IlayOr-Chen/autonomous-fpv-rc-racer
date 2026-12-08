"""Interactive FPV racing simulator implementing the unified ``CarInterface``.

Description:
    Combines ``RacingTrack``, ``CarKinematics``, ``FPVSimulatorRenderer``, and
    selectable ``TrackTheme`` palettes behind the exact same ``CarInterface``
    contract used by the physical UDP RC car. Supports both Manual driving
    (WASD/Arrows) and Full Autonomous driving through the Vision + PID loop.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple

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

    def __init__(self, theme_name: str = settings.SIM_THEME_WHITE_MAT) -> None:
        """Initialize track geometry, vehicle physics, renderer, and active theme.

        Description:
            Constructs all simulator components and positions the car cleanly
            on the start/finish straight.

        Args:
            theme_name (str): Initial track color theme identifier.

        Returns:
            None.
        """
        self._track: RacingTrack = RacingTrack()
        self._kinematics: CarKinematics = CarKinematics(self._track)
        self._renderer: FPVSimulatorRenderer = FPVSimulatorRenderer(self._track)
        self._theme: TrackTheme = get_theme(theme_name)
        self._connected: bool = False
        self._wheel_pct: float = settings.WHEEL_PERCENT_CENTER
        self._speed_pct: float = settings.SPEED_PERCENT_MIN
        self._trail: Deque[Tuple[float, float]] = deque(maxlen=settings.SIM_TRAIL_MAX_POINTS)
        self._record_trail_point()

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
        """Switch the simulator track visual theme dynamically at runtime.

        Description:
            Allows instant visual switching between White Mat, Dark Asphalt,
            and High-Contrast Gray without resetting car position.

        Args:
            theme_name (str): Theme name from ``settings.SIM_AVAILABLE_THEMES``.

        Returns:
            None.
        """
        self._theme = get_theme(theme_name)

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
        state = self._kinematics.step(
            wheel_pct=self._wheel_pct,
            speed_pct=self._speed_pct,
            dt=dt,
            theme_name=self._theme.name,
        )
        self._trail.append((state.x_m, state.y_m))
        fpv = self._renderer.render_fpv(state, self._theme)
        minimap = self._renderer.render_minimap(state, self._theme, list(self._trail))
        return SimulationSnapshot(
            fpv_frame=fpv,
            minimap_frame=minimap,
            state=state,
        )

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
