"""Ackermann/bicycle vehicle kinematics, 60-second race timer, and lap tracking.

Description:
    Integrates physical RC car motion from normalized ``wheel_pct`` [0, 100]%
    and ``speed_pct`` [0, 100]% commands, tracks completed laps via checkpoint-
    gated start/finish crossing, enforces the 60-second competition timer, and
    records cross-track error and off-track violation statistics.
"""

from dataclasses import dataclass
import math
from typing import Optional

from src.config import settings
from src.simulation.track import RacingTrack, TrackQueryResult


@dataclass(frozen=True)
class CarTelemetryState:
    """Snapshot of simulated vehicle pose, race progress, and safety telemetry.

    Description:
        Exposed to the Mission Control GUI sidebar, 2D mini-map, and automated
        lap-verification benchmarks on every simulation step.

    Args:
        x_m (float): World x-position in meters.
        y_m (float): World y-position in meters.
        yaw_rad (float): Vehicle heading in radians (y-down screen convention).
        speed_mps (float): Instantaneous longitudinal speed in m/s.
        steer_rad (float): Instantaneous front-wheel steering angle in radians.
        elapsed_time_sec (float): Elapsed race clock in seconds.
        remaining_time_sec (float): Remaining time in the 60-second race window.
        race_finished (bool): True once ``elapsed_time_sec >= RACE_DURATION_SEC``.
        laps_completed (int): Number of valid completed laps.
        lap_progress (float): Current fractional lap progress in [0.0, 1.0).
        last_lap_time_sec (Optional[float]): Duration of most recently completed lap.
        best_lap_time_sec (Optional[float]): Fastest completed lap duration.
        cross_track_error_m (float): Signed lateral error from track center (m).
        is_off_track (bool): True if car is currently outside lane boundaries.
        off_track_violations (int): Count of off-track excursion events.
        off_track_frames (int): Total frames spent off-track.
        theme_name (str): Active simulator visual theme identifier.
    """

    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float
    steer_rad: float
    elapsed_time_sec: float
    remaining_time_sec: float
    race_finished: bool
    laps_completed: int
    lap_progress: float
    last_lap_time_sec: Optional[float]
    best_lap_time_sec: Optional[float]
    cross_track_error_m: float
    is_off_track: bool
    off_track_violations: int
    off_track_frames: int
    theme_name: str


class CarKinematics:
    """Bicycle/Ackermann RC car dynamics plus automatic lap & off-track tracking.

    Description:
        Models smooth first-order actuator response on throttle and steering,
        updates ``(x, y, yaw)``, evaluates track projection via ``RacingTrack``,
        and maintains accurate lap count and 60-second race timer state.

    Args:
        track (RacingTrack): Racing circuit used for starting pose and queries.
    """

    def __init__(self, track: RacingTrack, real_mini_rc_mode: bool = False) -> None:
        """Initialize vehicle kinematics at the track start/finish pose.

        input: track (RacingTrack), real_mini_rc_mode (bool) True to use physical 4cm mini-RC chassis & tire scrub
        output: None
        """
        self._track: RacingTrack = track
        self._real_mini_rc_mode: bool = bool(real_mini_rc_mode or track.real_mini_rc_mode)
        self._x_m: float = 0.0
        self._y_m: float = 0.0
        self._yaw_rad: float = 0.0
        self._speed_mps: float = 0.0
        self._steer_rad: float = 0.0
        self._elapsed_sec: float = 0.0
        self._laps_completed: int = 0
        self._lap_start_sec: float = 0.0
        self._last_lap_sec: Optional[float] = None
        self._best_lap_sec: Optional[float] = None
        self._prev_progress: float = 0.0
        self._passed_halfway: bool = False
        self._off_track_violations: int = 0
        self._off_track_frames: int = 0
        self._was_off_track: bool = False
        self.reset()

    def reset(self) -> None:
        """Reset car pose, velocity, 60-second race clock, lap count, and violations.

        Description:
            Places the vehicle at rest on the start/finish line aligned with
            the opening straightaway.

        Args:
            None.

        Returns:
            None.
        """
        start_x, start_y, start_yaw = self._track.get_start_pose()
        self._x_m = start_x
        self._y_m = start_y
        self._yaw_rad = start_yaw
        self._speed_mps = 0.0
        self._steer_rad = 0.0
        self._elapsed_sec = 0.0
        self._laps_completed = 0
        self._lap_start_sec = 0.0
        self._last_lap_sec = None
        self._best_lap_sec = None
        self._prev_progress = 0.0
        self._passed_halfway = False
        self._off_track_violations = 0
        self._off_track_frames = 0
        self._was_off_track = False

    def immediate_stop(self) -> None:
        """Zero vehicle velocity and center steering immediately (Emergency Stop).

        Description:
            Simulates instant emergency braking without resetting lap progress.

        Args:
            None.

        Returns:
            None.
        """
        self._speed_mps = 0.0
        self._steer_rad = 0.0

    def set_pose(self, x_m: float, y_m: float, yaw_rad: float) -> None:
        """Place the simulated vehicle at an explicit world pose with zero velocity.

        Description:
            Enables deterministic off-track recovery tests and interactive
            scenario placement without altering the track geometry.

        Args:
            x_m (float): Target world x-coordinate in meters.
            y_m (float): Target world y-coordinate in meters.
            yaw_rad (float): Target heading angle in radians.

        Returns:
            None.
        """
        self._x_m = float(x_m)
        self._y_m = float(y_m)
        self._yaw_rad = float(yaw_rad)
        self._speed_mps = 0.0
        self._steer_rad = 0.0

    def step(
        self,
        wheel_pct: float,
        speed_pct: float,
        dt: float,
        theme_name: str,
    ) -> CarTelemetryState:
        """Advance vehicle physics and race telemetry by one time step ``dt``.

        Description:
            Maps ``wheel_pct`` [0, 100]% to steering angle ``[-max_steer, +max_steer]``
            and ``speed_pct`` to target velocity, applies first-order servo/motor
            dynamics, integrates Ackermann motion, and updates lap counter,
            60-second countdown, and off-track violation metrics.

        Args:
            wheel_pct (float): Commanded steering percentage (50% = straight).
            speed_pct (float): Commanded speed percentage (0-100% forward, or
                negative in manual reverse).
            dt (float): Integration time step in seconds.
            theme_name (str): Active simulator theme name for telemetry snapshot.

        Returns:
            CarTelemetryState: Updated pose and race telemetry snapshot.
        """
        safe_dt = max(settings.SIM_MIN_DT_SEC, min(settings.SIM_MAX_DT_SEC, float(dt)))

        # Normalized steering in [-1.0, +1.0]: >50% = right (+steer_rad)
        steer_norm = (
            max(settings.WHEEL_PERCENT_MIN, min(settings.WHEEL_PERCENT_MAX, float(wheel_pct)))
            - settings.WHEEL_PERCENT_CENTER
        ) / settings.WHEEL_PERCENT_CENTER
        if self._real_mini_rc_mode:
            chassis = settings.REAL_CHASSIS_PROFILE
            target_steer_rad = steer_norm * chassis.max_steer_rad
            raw_target_mps = chassis.speed_pct_to_mps(float(speed_pct))
            # Physical foam-mat full-lock front-tire scrub reduces longitudinal speed in tight turns
            scrub_scale = 1.0 - settings.SIM_REAL_TIRE_SCRUB_MAX_LOSS * (steer_norm * steer_norm)
            target_speed_mps = raw_target_mps * scrub_scale
            steer_resp = settings.SIM_REAL_CAR_STEER_RESPONSE
            accel_resp = settings.SIM_REAL_CAR_ACCEL_RESPONSE
            wheelbase_m = chassis.wheelbase_m
        else:
            target_steer_rad = steer_norm * settings.SIM_CAR_MAX_STEER_RAD
            # Target speed (m/s)
            if speed_pct >= 0.0:
                spd_norm = (
                    min(settings.SPEED_PERCENT_MAX, float(speed_pct)) / settings.SPEED_PERCENT_MAX
                )
                target_speed_mps = spd_norm * settings.SIM_CAR_MAX_SPEED_MPS
            else:
                rev_scale = abs(settings.SPEED_PERCENT_MIN_REVERSE)
                rev_norm = min(rev_scale, abs(float(speed_pct))) / rev_scale
                target_speed_mps = -rev_norm * settings.SIM_CAR_MAX_REVERSE_MPS
            steer_resp = settings.SIM_CAR_STEER_RESPONSE
            accel_resp = settings.SIM_CAR_ACCEL_RESPONSE
            wheelbase_m = settings.SIM_CAR_WHEELBASE_M

        # First-order actuator lag for smooth, realistic RC dynamics
        steer_alpha = min(1.0, steer_resp * safe_dt)
        accel_alpha = min(1.0, accel_resp * safe_dt)
        self._steer_rad += (target_steer_rad - self._steer_rad) * steer_alpha
        self._speed_mps += (target_speed_mps - self._speed_mps) * accel_alpha

        # Bicycle / Ackermann kinematic integration
        self._x_m += self._speed_mps * math.cos(self._yaw_rad) * safe_dt
        self._y_m += self._speed_mps * math.sin(self._yaw_rad) * safe_dt
        yaw_rate = (self._speed_mps / wheelbase_m) * math.tan(self._steer_rad)
        self._yaw_rad = math.atan2(
            math.sin(self._yaw_rad + yaw_rate * safe_dt),
            math.cos(self._yaw_rad + yaw_rate * safe_dt),
        )
        self._elapsed_sec += safe_dt

        query = self._track.query_pose(self._x_m, self._y_m)

        # Checkpoint-gated forward lap counting
        if (
            settings.SIM_LAP_HALFWAY_CHECKPOINT
            <= query.progress
            <= settings.SIM_LAP_HALFWAY_UPPER_CHECKPOINT
        ):
            self._passed_halfway = True

        if (
            self._passed_halfway
            and self._prev_progress > settings.SIM_LAP_WRAP_HIGH_THRESHOLD
            and query.progress < settings.SIM_LAP_WRAP_LOW_THRESHOLD
        ):
            self._laps_completed += 1
            lap_duration = self._elapsed_sec - self._lap_start_sec
            self._last_lap_sec = lap_duration
            if self._best_lap_sec is None or lap_duration < self._best_lap_sec:
                self._best_lap_sec = lap_duration
            self._lap_start_sec = self._elapsed_sec
            self._passed_halfway = False

        self._prev_progress = query.progress

        # Off-track violation tracking
        if query.is_off_track:
            self._off_track_frames += 1
            if not self._was_off_track:
                self._off_track_violations += 1
        self._was_off_track = query.is_off_track

        return self.snapshot(theme_name=theme_name, precomputed_query=query)

    def snapshot(
        self,
        theme_name: str,
        precomputed_query: Optional[TrackQueryResult] = None,
    ) -> CarTelemetryState:
        """Build an immutable ``CarTelemetryState`` for the current pose.

        Description:
            Queries ``RacingTrack`` if no precomputed query is supplied and
            packages all kinematic and race-clock fields.

        Args:
            theme_name (str): Active simulator visual theme identifier.
            precomputed_query (Optional[TrackQueryResult]): Optional precomputed
                track projection result.

        Returns:
            CarTelemetryState: Current vehicle telemetry snapshot.
        """
        query = (
            precomputed_query
            if precomputed_query is not None
            else self._track.query_pose(self._x_m, self._y_m)
        )
        remaining = max(0.0, settings.RACE_DURATION_SEC - self._elapsed_sec)
        return CarTelemetryState(
            x_m=self._x_m,
            y_m=self._y_m,
            yaw_rad=self._yaw_rad,
            speed_mps=self._speed_mps,
            steer_rad=self._steer_rad,
            elapsed_time_sec=self._elapsed_sec,
            remaining_time_sec=remaining,
            race_finished=self._elapsed_sec >= settings.RACE_DURATION_SEC,
            laps_completed=self._laps_completed,
            lap_progress=query.progress,
            last_lap_time_sec=self._last_lap_sec,
            best_lap_time_sec=self._best_lap_sec,
            cross_track_error_m=query.cross_track_error_m,
            is_off_track=query.is_off_track,
            off_track_violations=self._off_track_violations,
            off_track_frames=self._off_track_frames,
            theme_name=theme_name,
        )
