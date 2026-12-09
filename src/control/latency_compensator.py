"""Kinematic bicycle latency compensator for RTSP + CV + UDP end-to-end delay.

Maintains a rolling buffer of recent steering/throttle commands and integrates
the car's forward pose across ``system_latency_ms`` before transforming ground-
plane dash coordinates into the predicted future vehicle frame.
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, List, Tuple

from src.config import settings


@dataclass(frozen=True)
class PredictedPose:
    """Predicted vehicle pose offset after integrating across system latency.

    input: x_fwd_m (float), y_lat_m (float), yaw_rad (float)
    output: immutable PredictedPose dataclass in meters and radians
    """

    x_fwd_m: float
    y_lat_m: float
    yaw_rad: float


class LatencyCompensator:
    """Projects vehicle pose forward over end-to-end system latency via bicycle kinematics.

    input: latency_ms (float) configured end-to-end latency in milliseconds
    output: initialized LatencyCompensator with empty command history
    """

    def __init__(self, latency_ms: float = settings.DEFAULT_SYSTEM_LATENCY_MS) -> None:
        """Initialize command history buffer and active latency duration.

        input: latency_ms (float)
        output: None
        """
        self._latency_ms: float = max(
            settings.MIN_SYSTEM_LATENCY_MS,
            min(settings.MAX_SYSTEM_LATENCY_MS, float(latency_ms)),
        )
        self._history: Deque[Tuple[float, float, float]] = deque(
            maxlen=settings.LATENCY_HISTORY_MAX_LEN
        )

    @property
    def latency_ms(self) -> float:
        """Return currently configured system latency in milliseconds.

        input: none
        output: latency float in milliseconds
        """
        return self._latency_ms

    def set_latency_ms(self, latency_ms: float) -> None:
        """Update configured system latency duration live from profile or GUI slider.

        input: latency_ms (float)
        output: None
        """
        self._latency_ms = max(
            settings.MIN_SYSTEM_LATENCY_MS,
            min(settings.MAX_SYSTEM_LATENCY_MS, float(latency_ms)),
        )

    def reset(self) -> None:
        """Clear the recent actuator command history buffer.

        input: none
        output: None
        """
        self._history.clear()

    def record_command(
        self,
        wheel_pct: float,
        speed_pct: float,
        dt: float,
    ) -> None:
        """Append the latest issued steering and speed command into the latency ring buffer.

        input: wheel_pct (float), speed_pct (float), dt (float)
        output: None
        """
        safe_dt = max(
            settings.PID_MIN_DT_SEC,
            min(settings.PID_MAX_DT_SEC, float(dt) if math.isfinite(dt) else settings.SIM_DT_SEC),
        )
        self._history.append((float(wheel_pct), float(speed_pct), safe_dt))

    def predict_pose(
        self,
        fallback_wheel_pct: float = settings.WHEEL_PERCENT_CENTER,
        fallback_speed_mps: float = 0.0,
    ) -> PredictedPose:
        """Integrate the kinematic bicycle model forward by ``latency_ms``.

        input: fallback_wheel_pct (float), fallback_speed_mps (float)
        output: PredictedPose representing estimated forward travel and yaw rotation
        """
        horizon_sec = self._latency_ms / settings.MS_PER_SECOND
        if horizon_sec <= settings.EPSILON_SAFE_DIV:
            return PredictedPose(x_fwd_m=0.0, y_lat_m=0.0, yaw_rad=0.0)

        # Build time-ordered command slices covering the last horizon_sec
        slices: List[Tuple[float, float, float]] = []
        covered = 0.0
        for wheel_pct, speed_pct, step_dt in reversed(self._history):
            take = min(step_dt, horizon_sec - covered)
            if take <= 0.0:
                break
            v_mps = (
                (speed_pct / settings.SPEED_PERCENT_MAX) * settings.SIM_CAR_MAX_SPEED_MPS
                if speed_pct >= 0.0
                else (speed_pct / settings.SPEED_PERCENT_MAX) * settings.SIM_CAR_MAX_REVERSE_MPS
            )
            slices.append((wheel_pct, v_mps, take))
            covered += take
            if covered >= horizon_sec - settings.EPSILON_SAFE_DIV:
                break
        slices.reverse()

        if covered < horizon_sec - settings.EPSILON_SAFE_DIV:
            slices.append((fallback_wheel_pct, fallback_speed_mps, horizon_sec - covered))

        x_fwd = 0.0
        y_lat = 0.0
        yaw = 0.0
        wheelbase = max(settings.EPSILON_SAFE_DIV, settings.SIM_CAR_WHEELBASE_M)
        substep_max = settings.LATENCY_COMP_SUBSTEP_SEC

        for wheel_pct, v_mps, dur in slices:
            steer_norm = (wheel_pct - settings.WHEEL_PERCENT_CENTER) / settings.WHEEL_PERCENT_CENTER
            delta_rad = max(
                -settings.SIM_CAR_MAX_STEER_RAD,
                min(settings.SIM_CAR_MAX_STEER_RAD, steer_norm * settings.SIM_CAR_MAX_STEER_RAD),
            )
            n_sub = max(1, int(math.ceil(dur / substep_max)))
            sub_dt = dur / float(n_sub)
            for _ in range(n_sub):
                x_fwd += v_mps * math.cos(yaw) * sub_dt
                y_lat += v_mps * math.sin(yaw) * sub_dt
                yaw += (v_mps / wheelbase) * math.tan(delta_rad) * sub_dt

        return PredictedPose(x_fwd_m=x_fwd, y_lat_m=y_lat, yaw_rad=yaw)

    def compensate_ground_points(
        self,
        ground_points: List[Tuple[float, float]],
        fallback_wheel_pct: float = settings.WHEEL_PERCENT_CENTER,
        fallback_speed_mps: float = 0.0,
    ) -> Tuple[List[Tuple[float, float]], PredictedPose]:
        """Transform ground-plane trajectory points (z_fwd_m, y_lat_m) into the predicted pose frame.

        input: ground_points (List[Tuple[float, float]]), fallback_wheel_pct (float), fallback_speed_mps (float)
        output: tuple of (compensated_ground_points, PredictedPose)
        """
        pose = self.predict_pose(
            fallback_wheel_pct=fallback_wheel_pct,
            fallback_speed_mps=fallback_speed_mps,
        )
        if not ground_points or self._latency_ms <= settings.EPSILON_SAFE_DIV:
            return (list(ground_points), pose)

        cos_y = math.cos(pose.yaw_rad)
        sin_y = math.sin(pose.yaw_rad)
        transformed: List[Tuple[float, float]] = []
        for z_m, y_m in ground_points:
            dz = z_m - pose.x_fwd_m
            dy = y_m - pose.y_lat_m
            z_comp = max(settings.GROUND_MIN_DZ_M, dz * cos_y + dy * sin_y)
            y_comp = -dz * sin_y + dy * cos_y
            transformed.append((z_comp, y_comp))
        return (transformed, pose)
