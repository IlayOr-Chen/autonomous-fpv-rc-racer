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
        real_mini_rc_mode: bool = False,
    ) -> None:
        """Precompute pinhole camera ground-plane ray tables and backdrop caches.

        input: track (RacingTrack), fpv_width (int), fpv_height (int), minimap_size (int), real_mini_rc_mode (bool)
        output: None
        """
        self._track: RacingTrack = track
        self._width: int = fpv_width
        self._height: int = fpv_height
        self._minimap_size: int = minimap_size
        self._real_mini_rc_mode: bool = bool(real_mini_rc_mode or track.real_mini_rc_mode)

        # Pinhole camera intrinsics
        hfov_deg = (
            settings.SIM_REAL_CAMERA_HFOV_DEG
            if self._real_mini_rc_mode
            else settings.SIM_CAMERA_HFOV_DEG
        )
        hfov_rad = math.radians(hfov_deg)
        fx = (float(fpv_width) * 0.5) / math.tan(hfov_rad * 0.5)
        fy = fx
        cx = float(fpv_width) * 0.5
        cy = float(fpv_height) * 0.5

        pitch = (
            settings.SIM_REAL_CAMERA_PITCH_RAD
            if self._real_mini_rc_mode
            else settings.SIM_CAMERA_PITCH_RAD
        )
        cam_h = (
            settings.SIM_REAL_CAMERA_HEIGHT_M
            if self._real_mini_rc_mode
            else settings.SIM_CAMERA_HEIGHT_M
        )
        near_plane = (
            settings.SIM_REAL_CAMERA_NEAR_PLANE_M
            if self._real_mini_rc_mode
            else settings.SIM_CAMERA_NEAR_PLANE_M
        )
        far_plane = (
            settings.SIM_REAL_CAMERA_FAR_PLANE_M
            if self._real_mini_rc_mode
            else settings.SIM_CAMERA_FAR_PLANE_M
        )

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
        tan_angle = np.maximum(np.tan(ray_angle), settings.SIM_MIN_RAY_TAN)

        forward_m = cam_h / tan_angle
        # Clip extreme horizon rays cleanly to far plane
        valid_ground = (forward_m >= near_plane) & (forward_m <= far_plane)
        forward_m = np.clip(forward_m, near_plane, far_plane)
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
        arrow_len = settings.SIM_MINIMAP_ARROW_LEN_PX
        tip_x = int(round(cx + math.cos(state.yaw_rad) * arrow_len))
        tip_y = int(round(cy + math.sin(state.yaw_rad) * arrow_len))
        car_color = (
            settings.COLOR_OFF_TRACK_BGR
            if state.is_off_track
            else settings.COLOR_YELLOW_CENTER_BGR
        )
        cv2.circle(
            canvas,
            (cx, cy),
            settings.SIM_MINIMAP_CAR_OUTLINE_R_PX,
            settings.OVERLAY_OUTLINE_BGR,
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas,
            (cx, cy),
            settings.SIM_MINIMAP_CAR_INNER_R_PX,
            car_color,
            -1,
            cv2.LINE_AA,
        )
        cv2.arrowedLine(
            canvas,
            (cx, cy),
            (tip_x, tip_y),
            car_color,
            2,
            cv2.LINE_AA,
            tipLength=settings.SIM_MINIMAP_ARROW_TIP_LENGTH,
        )

        # Compact lap badge at top-left of mini-map (+ F1 sector / purple best lap on F1 theme)
        sector_idx = min(
            settings.SIM_F1_SECTOR_COUNT,
            max(1, int(state.lap_progress * settings.SIM_F1_SECTOR_COUNT) + 1),
        )
        if theme.name == settings.SIM_THEME_F1_GRAND_PRIX:
            label = f"L{state.laps_completed + 1} S{sector_idx}  {state.remaining_time_sec:4.1f}s"
            cv2.putText(
                canvas,
                label,
                (settings.SIM_MINIMAP_LABEL_X_PX, settings.SIM_MINIMAP_LABEL_Y_PX),
                cv2.FONT_HERSHEY_SIMPLEX,
                settings.SIM_MINIMAP_LABEL_FONT_SCALE,
                settings.COLOR_HUD_TEXT_BGR,
                1,
                cv2.LINE_AA,
            )
            if state.best_lap_time_sec is not None:
                cv2.putText(
                    canvas,
                    f"BEST {state.best_lap_time_sec:4.2f}s",
                    (settings.SIM_MINIMAP_LABEL_X_PX, self._minimap_size - settings.SIM_MINIMAP_LABEL_X_PX),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    settings.SIM_F1_HUD_LABEL_FONT_SCALE,
                    settings.SIM_THEME_F1_PURPLE_BEST_BGR,
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                canvas,
                f"LAP {state.laps_completed}  {state.remaining_time_sec:4.1f}s",
                (settings.SIM_MINIMAP_LABEL_X_PX, settings.SIM_MINIMAP_LABEL_Y_PX),
                cv2.FONT_HERSHEY_SIMPLEX,
                settings.SIM_MINIMAP_LABEL_FONT_SCALE,
                settings.COLOR_HUD_TEXT_BGR,
                1,
                cv2.LINE_AA,
            )
        return canvas

    @staticmethod
    def render_f1_broadcast_hud(
        canvas: np.ndarray,
        state: CarTelemetryState,
        wheel_pct: float,
        speed_pct: float,
        max_speed_mps: float = settings.SIM_CAR_MAX_SPEED_MPS,
    ) -> np.ndarray:
        """Render a Formula 1 TV broadcast telemetry pod (RPM LEDs, km/h, Gear, DRS, G-force) onto display canvas.

        input: canvas (np.ndarray), state (CarTelemetryState), wheel_pct (float), speed_pct (float), max_speed_mps (float)
        output: annotated BGR display canvas with Formula 1 cockpit telemetry pod
        """
        h, w = canvas.shape[:2]
        pod_w = min(settings.SIM_F1_HUD_POD_WIDTH_PX, w - settings.SIM_F1_HUD_POD_BOTTOM_MARGIN_PX * 2)
        pod_h = settings.SIM_F1_HUD_POD_HEIGHT_PX
        if pod_w <= 0 or h <= pod_h + settings.SIM_F1_HUD_POD_BOTTOM_MARGIN_PX * 2:
            return canvas

        x0 = (w - pod_w) // 2
        y0 = h - pod_h - settings.SIM_F1_HUD_POD_BOTTOM_MARGIN_PX
        x1 = x0 + pod_w
        y1 = y0 + pod_h

        roi = canvas[y0:y1, x0:x1]
        bg = np.full_like(roi, settings.COLOR_HUD_BG_BGR)
        cv2.addWeighted(
            bg,
            settings.SIM_F1_HUD_POD_ALPHA,
            roi,
            1.0 - settings.SIM_F1_HUD_POD_ALPHA,
            0.0,
            dst=roi,
        )
        cv2.rectangle(canvas, (x0, y0), (x1, y1), settings.SIM_THEME_F1_KERB_RED_BGR, 1, cv2.LINE_AA)

        # 1. 15-LED Formula 1 steering-wheel RPM shift-light strip
        spd_ratio = max(
            0.0,
            min(1.0, abs(float(state.speed_mps)) / max(settings.EPSILON_SAFE_DIV, float(max_speed_mps))),
        )
        led_count = settings.SIM_F1_HUD_LED_COUNT
        lit_leds = int(round(spd_ratio * float(led_count)))
        led_y = y0 + settings.SIM_F1_HUD_LED_Y_OFFSET_PX
        led_margin_x = settings.SIM_F1_HUD_POD_BOTTOM_MARGIN_PX * 2
        led_span = max(1, pod_w - led_margin_x * 2)
        for idx in range(led_count):
            lx = x0 + led_margin_x + int(round((float(idx) / float(max(1, led_count - 1))) * led_span))
            if idx < lit_leds:
                if idx < settings.SIM_F1_HUD_GREEN_LEDS:
                    l_col = settings.SIM_THEME_F1_LED_GREEN_BGR
                elif idx < settings.SIM_F1_HUD_RED_LEDS:
                    l_col = settings.SIM_THEME_F1_LED_RED_BGR
                else:
                    l_col = settings.SIM_THEME_F1_LED_BLUE_BGR
            else:
                l_col = settings.SIM_THEME_F1_LED_OFF_BGR
            cv2.circle(canvas, (lx, led_y), settings.SIM_F1_HUD_LED_RADIUS_PX, l_col, -1, cv2.LINE_AA)

        # 2. Virtual F1 km/h speed, Gear (N / 1-8), and glowing DRS badge
        kmh = int(round(spd_ratio * settings.SIM_F1_MAX_VIRTUAL_KMH))
        gear_lbl = (
            "N"
            if kmh <= 2
            else str(max(1, min(settings.SIM_F1_MAX_GEAR, 1 + int(spd_ratio * (settings.SIM_F1_MAX_GEAR - 1)))))
        )
        steer_dev = abs(float(wheel_pct) - settings.WHEEL_PERCENT_CENTER)
        drs_active = (
            float(speed_pct) >= settings.SIM_F1_DRS_MIN_SPEED_PCT
            and steer_dev <= settings.SIM_F1_DRS_MAX_STEER_DEV_PCT
        )
        speed_y = y0 + settings.SIM_F1_HUD_SPEED_Y_OFFSET_PX
        sub_y = y0 + settings.SIM_F1_HUD_SUB_Y_OFFSET_PX

        cv2.putText(
            canvas,
            f"G{gear_lbl}",
            (x0 + settings.SIM_F1_HUD_POD_BOTTOM_MARGIN_PX, speed_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.SIM_F1_HUD_GEAR_FONT_SCALE,
            settings.COLOR_YELLOW_CENTER_BGR,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{kmh:3d} KM/H",
            (x0 + pod_w // 4, speed_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.SIM_F1_HUD_SPEED_FONT_SCALE,
            settings.COLOR_HUD_TEXT_BGR,
            2,
            cv2.LINE_AA,
        )
        drs_col = (
            settings.SIM_THEME_F1_DRS_ACTIVE_BGR
            if drs_active
            else settings.SIM_THEME_F1_DRS_IDLE_BGR
        )
        cv2.putText(
            canvas,
            "DRS",
            (x1 - settings.SIM_F1_HUD_POD_BOTTOM_MARGIN_PX * 5, speed_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.SIM_F1_HUD_LABEL_FONT_SCALE + 0.12,
            drs_col,
            2 if drs_active else 1,
            cv2.LINE_AA,
        )

        # 3. Bottom sub-strip: Sector + Live Lateral G-Force readout + Purple Best Lap
        steer_norm = (float(wheel_pct) - settings.WHEEL_PERCENT_CENTER) / max(
            settings.EPSILON_SAFE_DIV, settings.WHEEL_PERCENT_CENTER
        )
        lat_g = min(
            settings.SIM_F1_MAX_LAT_G,
            abs(steer_norm) * (spd_ratio * spd_ratio) * settings.SIM_F1_MAX_LAT_G,
        )
        sector_idx = min(
            settings.SIM_F1_SECTOR_COUNT,
            max(1, int(state.lap_progress * settings.SIM_F1_SECTOR_COUNT) + 1),
        )
        best_txt = (
            f"PB {state.best_lap_time_sec:4.1f}s"
            if state.best_lap_time_sec is not None
            else f"LAP {state.laps_completed + 1}"
        )
        cv2.putText(
            canvas,
            f"S{sector_idx} | {lat_g:3.1f}G",
            (x0 + settings.SIM_F1_HUD_POD_BOTTOM_MARGIN_PX, sub_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.SIM_F1_HUD_LABEL_FONT_SCALE,
            settings.COLOR_CYAN_CARPET_BGR,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            best_txt,
            (x1 - settings.SIM_F1_HUD_POD_BOTTOM_MARGIN_PX * 8, sub_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.SIM_F1_HUD_LABEL_FONT_SCALE,
            (
                settings.SIM_THEME_F1_PURPLE_BEST_BGR
                if state.best_lap_time_sec is not None
                else settings.COLOR_HUD_TEXT_BGR
            ),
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

        if theme.name == settings.SIM_THEME_F1_GRAND_PRIX:
            bg = self._build_f1_stadium_backdrop(theme)
            self._backdrop_cache[theme.name] = bg
            return bg

        bg = np.full(
            (self._height, self._width, settings.BGR_CHANNEL_COUNT),
            theme.wall_upper_bgr,
            dtype=np.uint8,
        )
        h_row = self._horizon_row

        # Subtle vertical wall gradient + classroom desk silhouettes
        band_y = max(1, int(h_row * settings.SIM_BACKDROP_WALL_SPLIT_RATIO))
        bg[band_y:h_row, :] = theme.wall_lower_bgr

        # Overhead ceiling light panels & classroom desk clutter
        cv2.rectangle(
            bg,
            (int(self._width * settings.SIM_BACKDROP_LAMP1_X_START_RATIO), settings.SIM_BACKDROP_LAMP_Y0_PX),
            (int(self._width * settings.SIM_BACKDROP_LAMP1_X_END_RATIO), settings.SIM_BACKDROP_LAMP_Y1_PX),
            settings.SIM_BACKDROP_LAMP_COLOR_BGR,
            -1,
        )
        cv2.rectangle(
            bg,
            (int(self._width * settings.SIM_BACKDROP_LAMP2_X_START_RATIO), settings.SIM_BACKDROP_LAMP_Y0_PX),
            (int(self._width * settings.SIM_BACKDROP_LAMP2_X_END_RATIO), settings.SIM_BACKDROP_LAMP_Y1_PX),
            settings.SIM_BACKDROP_LAMP_COLOR_BGR,
            -1,
        )
        cv2.rectangle(
            bg,
            (settings.SIM_BACKDROP_DESK1_X0_PX, int(h_row * settings.SIM_BACKDROP_DESK1_Y_RATIO)),
            (settings.SIM_BACKDROP_DESK1_X1_PX, h_row - settings.SIM_BACKDROP_DESK1_BOTTOM_PAD_PX),
            settings.SIM_BACKDROP_DESK1_COLOR_BGR,
            -1,
        )
        cv2.rectangle(
            bg,
            (
                self._width - settings.SIM_BACKDROP_DESK2_RIGHT_INSET_PX,
                int(h_row * settings.SIM_BACKDROP_DESK2_Y_RATIO),
            ),
            (
                self._width - settings.SIM_BACKDROP_DESK2_EDGE_INSET_PX,
                h_row - settings.SIM_BACKDROP_DESK2_BOTTOM_PAD_PX,
            ),
            settings.SIM_BACKDROP_DESK2_COLOR_BGR,
            -1,
        )
        cv2.line(
            bg,
            (0, h_row - 1),
            (self._width, h_row - 1),
            settings.SIM_BACKDROP_HORIZON_COLOR_BGR,
            2,
        )

        self._backdrop_cache[theme.name] = bg
        return bg

    def _build_f1_stadium_backdrop(self, theme: TrackTheme) -> np.ndarray:
        """Render a Formula 1 twilight Grand Prix skybox with grandstands, floodlights, and start gantry.

        input: theme (TrackTheme) active F1 Grand Prix color palette
        output: BGR backdrop canvas of shape (H, W, 3)
        """
        bg = np.zeros(
            (self._height, self._width, settings.BGR_CHANNEL_COUNT),
            dtype=np.uint8,
        )
        h_row = max(2, self._horizon_row)
        top_c = np.array(theme.wall_upper_bgr, dtype=np.float32)
        bot_c = np.array(theme.wall_lower_bgr, dtype=np.float32)
        t_col = np.linspace(0.0, 1.0, h_row, dtype=np.float32)[:, None, None]
        sky = np.clip((1.0 - t_col) * top_c + t_col * bot_c, 0.0, 255.0).astype(np.uint8)
        bg[:h_row, :, :] = sky

        # Distant stadium grandstands along the circuit horizon
        stand_w = self._width // (settings.SIM_F1_STAND_COUNT + 1)
        stand_h = max(12, h_row // 4)
        for idx in range(settings.SIM_F1_STAND_COUNT):
            sx0 = int((idx + 0.35) * stand_w)
            sx1 = min(self._width - 4, sx0 + int(stand_w * 0.72))
            sy0 = max(4, h_row - stand_h)
            cv2.rectangle(bg, (sx0, sy0), (sx1, h_row - 3), settings.SIM_THEME_F1_STAND_DARK_BGR, -1)
            cv2.rectangle(bg, (sx0 - 3, sy0 - 4), (sx1 + 3, sy0 + 2), settings.SIM_THEME_F1_STAND_ROOF_BGR, -1)

        # Glowing stadium floodlight towers
        for idx in range(settings.SIM_F1_FLOODLIGHT_COUNT):
            fx = int(round((idx + 0.5) * (float(self._width) / float(settings.SIM_F1_FLOODLIGHT_COUNT))))
            fy_top = max(8, h_row // 3)
            cv2.line(bg, (fx, h_row - 3), (fx, fy_top), settings.SIM_THEME_F1_BARRIER_BGR, 2, cv2.LINE_AA)
            cv2.rectangle(
                bg,
                (fx - 7, fy_top - 4),
                (fx + 7, fy_top + 2),
                settings.SIM_THEME_F1_FLOODLIGHT_BGR,
                -1,
            )

        # Iconic red/white F1 start gantry bridge with 5 race start lights in center horizon
        gx0 = self._width // 3
        gx1 = (self._width * 2) // 3
        gy_top = max(14, h_row - stand_h - 10)
        gy_bot = min(h_row - 4, gy_top + 10)
        cv2.line(bg, (gx0, h_row - 2), (gx0, gy_top), settings.SIM_THEME_F1_GANTRY_WHITE_BGR, 3)
        cv2.line(bg, (gx1, h_row - 2), (gx1, gy_top), settings.SIM_THEME_F1_GANTRY_WHITE_BGR, 3)
        cv2.rectangle(bg, (gx0, gy_top), (gx1, gy_bot), settings.SIM_THEME_F1_GANTRY_RED_BGR, -1)
        cv2.rectangle(bg, (gx0, gy_top), (gx1, gy_bot), settings.SIM_THEME_F1_GANTRY_WHITE_BGR, 1)
        g_lights = settings.SIM_F1_GANTRY_LIGHT_COUNT
        for idx in range(g_lights):
            lx = gx0 + int(round((idx + 1) * float(gx1 - gx0) / float(g_lights + 1)))
            ly = (gy_top + gy_bot) // 2
            cv2.circle(bg, (lx, ly), 2, settings.SIM_THEME_F1_DRS_ACTIVE_BGR, -1, cv2.LINE_AA)

        # Trackside Armco barrier band at horizon
        cv2.line(bg, (0, h_row - 2), (self._width, h_row - 2), settings.SIM_THEME_F1_BARRIER_BGR, 3)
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
        canvas = np.full(
            (size, size, settings.BGR_CHANNEL_COUNT),
            settings.COLOR_HUD_BG_BGR,
            dtype=np.uint8,
        )
        pts = self._track.centerline

        lane_w_m = self._track.lane_width_m
        min_x = float(np.min(pts[:, 0])) - lane_w_m
        max_x = float(np.max(pts[:, 0])) + lane_w_m
        min_y = float(np.min(pts[:, 1])) - lane_w_m
        max_y = float(np.max(pts[:, 1])) + lane_w_m

        span_x = max(settings.SIM_MINIMAP_SPAN_EPSILON, max_x - min_x)
        span_y = max(settings.SIM_MINIMAP_SPAN_EPSILON, max_y - min_y)
        margin = settings.SIM_MINIMAP_MARGIN_PX
        scale = min((size - 2.0 * margin) / span_x, (size - 2.0 * margin) / span_y)
        off_x = (size - span_x * scale) * 0.5 - min_x * scale
        off_y = (size - span_y * scale) * 0.5 - min_y * scale + settings.SIM_MINIMAP_Y_BIAS_PX

        track_px = np.round(
            np.column_stack((pts[:, 0] * scale + off_x, pts[:, 1] * scale + off_y))
        ).astype(np.int32)

        lane_thick = max(
            settings.SIM_MINIMAP_MIN_LANE_THICK_PX,
            int(round(lane_w_m * scale)),
        )
        # Road ribbon + crisp border + dashed hint (+ F1 Sector 1/2/3 broadcast ribbon on F1 theme)
        cv2.polylines(
            canvas,
            [track_px],
            True,
            theme.line_bgr,
            lane_thick + settings.SIM_MINIMAP_BORDER_EXTRA_PX,
            cv2.LINE_AA,
        )
        cv2.polylines(canvas, [track_px], True, theme.mat_bgr, lane_thick, cv2.LINE_AA)
        if theme.name == settings.SIM_THEME_F1_GRAND_PRIX:
            n_pts = len(track_px)
            s1_end = n_pts // settings.SIM_F1_SECTOR_COUNT
            s2_end = (2 * n_pts) // settings.SIM_F1_SECTOR_COUNT
            sector_slices = (
                (track_px[: s1_end + 1], settings.SIM_THEME_F1_SECTOR1_BGR),
                (track_px[s1_end : s2_end + 1], settings.SIM_THEME_F1_SECTOR2_BGR),
                (np.vstack((track_px[s2_end:], track_px[:1])), settings.SIM_THEME_F1_SECTOR3_BGR),
            )
            for seg_pts, s_col in sector_slices:
                if len(seg_pts) >= 2:
                    cv2.polylines(canvas, [seg_pts], False, s_col, 2, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [track_px], True, theme.line_bgr, 1, cv2.LINE_AA)

        # Start/finish marker line at waypoint 0
        sx, sy = int(track_px[0, 0]), int(track_px[0, 1])
        cv2.line(
            canvas,
            (sx, sy - lane_thick // 2 - 2),
            (sx, sy + lane_thick // 2 + 2),
            settings.COLOR_SLOPE_VECTOR_BGR,
            settings.SIM_MINIMAP_START_LINE_THICK_PX,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (0, 0), (size - 1, size - 1), settings.COLOR_MINIMAP_FRAME_BGR, 1)

        result = (canvas, scale, off_x, off_y)
        self._minimap_base_cache[theme.name] = result
        return result
