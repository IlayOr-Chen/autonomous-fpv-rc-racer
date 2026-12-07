"""Low-angle wide-FOV perspective FPV renderer and 2D top-down mini-map renderer.

Description:
    Projects the metric 2D racing track texture onto a realistic 640x480
    first-person bumper-camera perspective using precomputed ground-plane ray
    tables and ``cv2.remap`` (>150 FPS on CPU), composites an indoor classroom
    horizon backdrop above the track, and renders a live 2D top-down mini-map
    showing track layout, start/finish line, car trail, and heading arrow.
"""

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.config import settings
from src.simulation.kinematics import CarTelemetryState
from src.simulation.themes import TrackTheme
from src.simulation.track import RacingTrack


class FPVSimulatorRenderer:
    """Fast vectorized FPV perspective projector and 2D Bird's-Eye mini-map renderer.

    Description:
        Precomputes camera ray-to-ground-plane forward and lateral lookup
        matrices once at startup so each frame only performs two lightweight
        NumPy array operations plus ``cv2.remap``.

    Args:
        track (RacingTrack): Racing circuit providing metric world textures.
        fpv_width (int): Output FPV frame width in pixels.
        fpv_height (int): Output FPV frame height in pixels.
        minimap_size (int): Square dimension of the 2D top-down mini-map.
    """

    def __init__(
        self,
        track: RacingTrack,
        fpv_width: int = settings.SIM_FPV_WIDTH,
        fpv_height: int = settings.SIM_FPV_HEIGHT,
        minimap_size: int = settings.SIM_MINIMAP_SIZE_PX,
    ) -> None:
        """Precompute pinhole camera ground-plane ray tables and backdrop caches.

        Description:
            Calculates per-pixel ground-plane ``(forward_m, lateral_m)`` arrays
            for all rows below the virtual camera horizon.

        Args:
            track (RacingTrack): Active racing circuit.
            fpv_width (int): FPV width in pixels.
            fpv_height (int): FPV height in pixels.
            minimap_size (int): Mini-map square pixel size.

        Returns:
            None.
        """
        self._track: RacingTrack = track
        self._width: int = fpv_width
        self._height: int = fpv_height
        self._minimap_size: int = minimap_size

        # Pinhole camera intrinsics
        hfov_rad = math.radians(settings.SIM_CAMERA_HFOV_DEG)
        fx = (float(fpv_width) * 0.5) / math.tan(hfov_rad * 0.5)
        fy = fx
        cx = float(fpv_width) * 0.5
        cy = float(fpv_height) * 0.5

        pitch = settings.SIM_CAMERA_PITCH_RAD
        cam_h = settings.SIM_CAMERA_HEIGHT_M

        # Horizon row sits where downward ray angle equals 0
        self._horizon_row: int = max(
            1,
            min(fpv_height - 2, int(math.floor(cy - fy * math.tan(pitch))) + 2),
        )

        ys = np.arange(self._horizon_row, fpv_height, dtype=np.float32)
        xs = np.arange(0, fpv_width, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)

        # Ray downward depression angle below horizontal
        ray_angle = np.arctan((grid_y - cy) / fy) + pitch
        tan_angle = np.maximum(np.tan(ray_angle), 1e-4)

        forward_m = cam_h / tan_angle
        # Clip extreme horizon rays cleanly to far plane
        valid_ground = (forward_m >= settings.SIM_CAMERA_NEAR_PLANE_M) & (
            forward_m <= settings.SIM_CAMERA_FAR_PLANE_M
        )
        forward_m = np.clip(
            forward_m,
            settings.SIM_CAMERA_NEAR_PLANE_M,
            settings.SIM_CAMERA_FAR_PLANE_M,
        )
        lateral_m = forward_m * ((grid_x - cx) / fx)

        self._ground_forward_m: np.ndarray = forward_m.astype(np.float32)
        self._ground_lateral_m: np.ndarray = lateral_m.astype(np.float32)
        self._ground_valid_mask: np.ndarray = valid_ground

        self._backdrop_cache: Dict[str, np.ndarray] = {}
        self._minimap_base_cache: Dict[str, Tuple[np.ndarray, float, float, float]] = {}

    def render_fpv(self, state: CarTelemetryState, theme: TrackTheme) -> np.ndarray:
        """Render a realistic low-angle FPV BGR camera frame from the car's pose.

        Description:
            Projects the cached top-down track texture onto the ground-plane
            rows via ``cv2.remap`` and composites the indoor room horizon above.

        Args:
            state (CarTelemetryState): Current vehicle pose and telemetry.
            theme (TrackTheme): Active visual color theme.

        Returns:
            np.ndarray: 640x480 BGR uint8 simulated FPV camera frame.
        """
        frame = self._get_room_backdrop(theme).copy()
        world_tex = self._track.get_world_texture(theme)
        min_x, min_y = self._track.world_origin_m
        ppm = float(self._track.pixels_per_meter)

        cos_y = float(math.cos(state.yaw_rad))
        sin_y = float(math.sin(state.yaw_rad))

        # World point = car_pos + forward * (cos, sin) + lateral * (-sin, cos)
        world_x = (
            state.x_m
            + self._ground_forward_m * cos_y
            - self._ground_lateral_m * sin_y
        )
        world_y = (
            state.y_m
            + self._ground_forward_m * sin_y
            + self._ground_lateral_m * cos_y
        )

        map_u = ((world_x - min_x) * ppm).astype(np.float32)
        map_v = ((world_y - min_y) * ppm).astype(np.float32)

        ground_bgr = cv2.remap(
            world_tex,
            map_u,
            map_v,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=theme.floor_bgr,
        )

        # Blend distant pixels beyond far plane smoothly into floor color
        if not np.all(self._ground_valid_mask):
            ground_bgr[~self._ground_valid_mask] = theme.floor_bgr

        frame[self._horizon_row : self._height, :] = ground_bgr
        return frame

    def render_minimap(
        self,
        state: CarTelemetryState,
        theme: TrackTheme,
        trail_m: List[Tuple[float, float]],
    ) -> np.ndarray:
        """Render a 2D Top-Down Bird's-Eye mini-map with live car pose and trail.

        Description:
            Draws the full closed circuit, start/finish checkered marker,
            recent driven trajectory trail, and a directional car indicator
            highlighting off-track warnings in red.

        Args:
            state (CarTelemetryState): Current vehicle telemetry and pose.
            theme (TrackTheme): Active visual track theme.
            trail_m (List[Tuple[float, float]]): Recent ``(x_m, y_m)`` positions.

        Returns:
            np.ndarray: Square BGR uint8 mini-map image.
        """
        base_img, scale, off_x, off_y = self._get_minimap_base(theme)
        canvas = base_img.copy()

        def _to_mm(xm: float, ym: float) -> Tuple[int, int]:
            """Map metric world coordinate to integer mini-map pixel.

            Description:
                Applies cached mini-map scale and centering offsets.

            Args:
                xm (float): World x in meters.
                ym (float): World y in meters.

            Returns:
                Tuple[int, int]: ``(px, py)`` mini-map coordinate.
            """
            return (
                int(round(xm * scale + off_x)),
                int(round(ym * scale + off_y)),
            )

        # Recent trail polyline
        if len(trail_m) >= 2:
            trail_pts = np.array([_to_mm(tx, ty) for tx, ty in trail_m], dtype=np.int32)
            cv2.polylines(
                canvas,
                [trail_pts],
                isClosed=False,
                color=settings.COLOR_CYAN_CARPET_BGR,
                thickness=2,
                lineType=cv2.LINE_AA,
            )

        # Live car marker + heading arrow
        cx, cy = _to_mm(state.x_m, state.y_m)
        arrow_len = 14.0
        tip_x = int(round(cx + math.cos(state.yaw_rad) * arrow_len))
        tip_y = int(round(cy + math.sin(state.yaw_rad) * arrow_len))
        car_color = (45, 60, 255) if state.is_off_track else settings.COLOR_YELLOW_CENTER_BGR
        cv2.circle(canvas, (cx, cy), 6, (15, 18, 24), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 4, car_color, -1, cv2.LINE_AA)
        cv2.arrowedLine(
            canvas,
            (cx, cy),
            (tip_x, tip_y),
            car_color,
            2,
            cv2.LINE_AA,
            tipLength=0.45,
        )

        # Compact lap badge at top-left of mini-map
        cv2.putText(
            canvas,
            f"LAP {state.laps_completed}  {state.remaining_time_sec:4.1f}s",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            settings.COLOR_HUD_TEXT_BGR,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _get_room_backdrop(self, theme: TrackTheme) -> np.ndarray:
        """Build and cache a realistic indoor classroom wall/desk horizon backdrop.

        Description:
            Provides upper-frame classroom clutter (walls, desks, ceiling lamp
            highlights) above the camera horizon so the simulator exercises the
            vision pipeline's ROI horizon filter realistically.

        Args:
            theme (TrackTheme): Active visual theme.

        Returns:
            np.ndarray: Cached BGR backdrop canvas of shape ``(H, W, 3)``.
        """
        cached = self._backdrop_cache.get(theme.name)
        if cached is not None:
            return cached

        bg = np.full((self._height, self._width, 3), theme.wall_upper_bgr, dtype=np.uint8)
        h_row = self._horizon_row

        # Subtle vertical wall gradient + classroom desk silhouettes
        band_y = max(1, int(h_row * 0.58))
        bg[band_y:h_row, :] = theme.wall_lower_bgr

        # Overhead ceiling light panels & classroom desk clutter
        cv2.rectangle(bg, (int(self._width * 0.12), 8), (int(self._width * 0.24), 26), (235, 240, 245), -1)
        cv2.rectangle(bg, (int(self._width * 0.68), 8), (int(self._width * 0.80), 26), (235, 240, 245), -1)
        cv2.rectangle(bg, (25, int(h_row * 0.48)), (185, h_row - 8), (68, 66, 64), -1)
        cv2.rectangle(bg, (self._width - 210, int(h_row * 0.42)), (self._width - 30, h_row - 6), (58, 56, 54), -1)
        cv2.line(bg, (0, h_row - 1), (self._width, h_row - 1), (48, 48, 48), 2)

        self._backdrop_cache[theme.name] = bg
        return bg

    def _get_minimap_base(
        self,
        theme: TrackTheme,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Render and cache the static 2D top-down track background for a theme.

        Description:
            Fits the entire closed racing circuit neatly inside the square
            mini-map with dark Tesla dashboard framing and a start/finish bar.

        Args:
            theme (TrackTheme): Active visual track theme.

        Returns:
            Tuple[np.ndarray, float, float, float]:
                ``(base_image, pixels_per_meter_scale, offset_x, offset_y)``.
        """
        cached = self._minimap_base_cache.get(theme.name)
        if cached is not None:
            return cached

        size = self._minimap_size
        canvas = np.full((size, size, 3), settings.COLOR_HUD_BG_BGR, dtype=np.uint8)
        pts = self._track.centerline

        min_x = float(np.min(pts[:, 0])) - settings.SIM_TRACK_LANE_WIDTH_M
        max_x = float(np.max(pts[:, 0])) + settings.SIM_TRACK_LANE_WIDTH_M
        min_y = float(np.min(pts[:, 1])) - settings.SIM_TRACK_LANE_WIDTH_M
        max_y = float(np.max(pts[:, 1])) + settings.SIM_TRACK_LANE_WIDTH_M

        span_x = max(1e-3, max_x - min_x)
        span_y = max(1e-3, max_y - min_y)
        margin = 24.0
        scale = min((size - 2.0 * margin) / span_x, (size - 2.0 * margin) / span_y)
        off_x = (size - span_x * scale) * 0.5 - min_x * scale
        off_y = (size - span_y * scale) * 0.5 - min_y * scale + 6.0

        track_px = np.round(
            np.column_stack((pts[:, 0] * scale + off_x, pts[:, 1] * scale + off_y))
        ).astype(np.int32)

        lane_thick = max(8, int(round(settings.SIM_TRACK_LANE_WIDTH_M * scale)))
        # Road ribbon + crisp border + dashed hint
        cv2.polylines(canvas, [track_px], True, theme.line_bgr, lane_thick + 3, cv2.LINE_AA)
        cv2.polylines(canvas, [track_px], True, theme.mat_bgr, lane_thick, cv2.LINE_AA)
        cv2.polylines(canvas, [track_px], True, theme.line_bgr, 1, cv2.LINE_AA)

        # Start/finish marker line at waypoint 0
        sx, sy = int(track_px[0, 0]), int(track_px[0, 1])
        cv2.line(
            canvas,
            (sx, sy - lane_thick // 2 - 2),
            (sx, sy + lane_thick // 2 + 2),
            (80, 255, 140),
            3,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (0, 0), (size - 1, size - 1), (70, 95, 120), 1)

        result = (canvas, scale, off_x, off_y)
        self._minimap_base_cache[theme.name] = result
        return result
