"""Parametric closed indoor racing track geometry with 90-degree turns and hairpins.

Description:
    Builds a realistic closed indoor racing circuit in metric 2D world space
    containing straightaways, sharp 90-degree corners, and a U-turn hairpin,
    together with solid borders, dashed center markings, exact cross-track
    error queries, and pre-rasterized top-down world textures per color theme.
"""

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import cv2
import numpy as np

from src.config import settings
from src.simulation.themes import TrackTheme


@dataclass(frozen=True)
class TrackQueryResult:
    """Closest-point track projection result for a given car position.

    Description:
        Reports the nearest centerline waypoint index, signed cross-track error
        in meters, normalized lap progress in [0.0, 1.0), track tangent heading,
        and whether the car is currently off-track.

    Args:
        nearest_index (int): Index into the ordered centerline waypoint array.
        cross_track_error_m (float): Signed lateral distance from centerline
            in meters (positive = right of centerline).
        progress (float): Normalized distance around the circuit in [0.0, 1.0).
        track_heading_rad (float): Forward tangent heading angle in radians.
        is_off_track (bool): True when ``|cross_track_error_m|`` exceeds lane half-width.
    """

    nearest_index: int
    cross_track_error_m: float
    progress: float
    track_heading_rad: float
    is_off_track: bool


class RacingTrack:
    """Closed indoor racing track with metric geometry and cached theme textures.

    Description:
        Constructs a smooth, drivable closed racing circuit via uniform cubic
        Catmull-Rom interpolation over hand-crafted indoor circuit control
        waypoints (two long straights, two 90-degree corners, and an inner
        U-turn hairpin chicane). Caches high-resolution top-down textures per
        ``TrackTheme`` for ultra-fast FPV ground-plane perspective remapping.
    """

    def __init__(self, real_mini_rc_mode: bool = False) -> None:
        """Build closed circuit centerline, borders, arclength table, and world bounds.

        input: real_mini_rc_mode (bool) True to build the real-scale Pink Track #4 mini-RC layout
        output: None
        """
        self._real_mini_rc_mode: bool = bool(real_mini_rc_mode)
        self._lane_width_m: float = (
            settings.SIM_REAL_TRACK_LANE_WIDTH_M
            if self._real_mini_rc_mode
            else settings.SIM_TRACK_LANE_WIDTH_M
        )
        self._border_width_m: float = (
            settings.SIM_REAL_TRACK_BORDER_WIDTH_M
            if self._real_mini_rc_mode
            else settings.SIM_TRACK_BORDER_WIDTH_M
        )
        self._dash_width_m: float = (
            settings.SIM_REAL_TRACK_DASH_WIDTH_M
            if self._real_mini_rc_mode
            else settings.SIM_TRACK_DASH_WIDTH_M
        )
        self._dash_length_m: float = (
            settings.SIM_REAL_TRACK_DASH_LENGTH_M
            if self._real_mini_rc_mode
            else settings.SIM_TRACK_DASH_LENGTH_M
        )
        self._dash_gap_m: float = (
            settings.SIM_REAL_TRACK_DASH_GAP_M
            if self._real_mini_rc_mode
            else settings.SIM_TRACK_DASH_GAP_M
        )
        self._mat_outer_margin_m: float = (
            settings.SIM_REAL_MAT_OUTER_MARGIN_M
            if self._real_mini_rc_mode
            else settings.SIM_MAT_OUTER_MARGIN_M
        )
        control_pts = np.array(
            (
                settings.SIM_REAL_TRACK_CONTROL_POINTS
                if self._real_mini_rc_mode
                else settings.SIM_TRACK_CONTROL_POINTS
            ),
            dtype=np.float64,
        )

        self._centerline: np.ndarray = self._build_uniform_closed_curve(
            control_pts,
            settings.SIM_TRACK_SAMPLE_POINTS,
        )
        self._num_pts: int = len(self._centerline)

        # Compute forward unit tangents, right-hand normals (in y-down world coords), and arclength
        next_pts = np.roll(self._centerline, -1, axis=0)
        prev_pts = np.roll(self._centerline, 1, axis=0)
        tangents = next_pts - prev_pts
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        self._tangents: np.ndarray = tangents / np.maximum(norms, settings.EPSILON_NORM)
        # Rightward normal in screen/y-down coordinates: (-ty, tx)
        self._right_normals: np.ndarray = np.column_stack(
            (-self._tangents[:, 1], self._tangents[:, 0])
        )
        self._headings: np.ndarray = np.arctan2(
            self._tangents[:, 1],
            self._tangents[:, 0],
        )

        seg_lengths = np.linalg.norm(next_pts - self._centerline, axis=1)
        self._cumulative_s: np.ndarray = np.concatenate(
            ([0.0], np.cumsum(seg_lengths[:-1]))
        )
        self._total_length_m: float = float(np.sum(seg_lengths))

        half_w = self._lane_width_m * 0.5
        self._left_border: np.ndarray = self._centerline - self._right_normals * half_w
        self._right_border: np.ndarray = self._centerline + self._right_normals * half_w

        # Metric world bounding box with generous room floor padding around the mat
        pad = (
            settings.SIM_REAL_WORLD_PADDING_M
            if self._real_mini_rc_mode
            else settings.SIM_WORLD_PADDING_M
        )
        self._min_x: float = float(np.min(self._centerline[:, 0])) - pad
        self._max_x: float = float(np.max(self._centerline[:, 0])) + pad
        self._min_y: float = float(np.min(self._centerline[:, 1])) - pad
        self._max_y: float = float(np.max(self._centerline[:, 1])) + pad

        self._ppm: float = (
            settings.SIM_REAL_WORLD_PIXELS_PER_METER
            if self._real_mini_rc_mode
            else settings.SIM_WORLD_PIXELS_PER_METER
        )
        self._world_w_px: int = int(math.ceil((self._max_x - self._min_x) * self._ppm))
        self._world_h_px: int = int(math.ceil((self._max_y - self._min_y) * self._ppm))

        self._texture_cache: Dict[str, np.ndarray] = {}

    @property
    def lane_width_m(self) -> float:
        """Return physical track lane width in meters.

        input: none
        output: lane width float in meters
        """
        return self._lane_width_m

    @property
    def real_mini_rc_mode(self) -> bool:
        """Return True when using real-scale Pink Track #4 mini-RC geometry.

        input: none
        output: boolean flag indicating real mini-RC scale
        """
        return self._real_mini_rc_mode

    @property
    def total_length_m(self) -> float:
        """Return total closed-loop track length in meters.

        Description:
            Used for lap-speed telemetry and benchmark reporting.

        Args:
            None.

        Returns:
            float: Track perimeter length in meters.
        """
        return self._total_length_m

    @property
    def centerline(self) -> np.ndarray:
        """Return the ``(N, 2)`` array of ordered centerline coordinates in meters.

        Description:
            Exposed for mini-map rendering and geometry tests.

        Args:
            None.

        Returns:
            np.ndarray: Centerline waypoints in metric world space.
        """
        return self._centerline

    @property
    def world_origin_m(self) -> Tuple[float, float]:
        """Return the top-left metric world coordinate ``(min_x, min_y)`` of the texture.

        Description:
            Maps world metric coordinates into pixel indices of cached textures.

        Args:
            None.

        Returns:
            Tuple[float, float]: ``(min_x, min_y)`` in meters.
        """
        return (self._min_x, self._min_y)

    @property
    def pixels_per_meter(self) -> float:
        """Return world texture resolution in pixels per meter.

        Description:
            Used by the FPV perspective projector when remapping ground pixels.

        Args:
            None.

        Returns:
            float: Pixels per meter scale factor.
        """
        return self._ppm

    def get_start_pose(self) -> Tuple[float, float, float]:
        """Return the canonical starting pose ``(x, y, yaw_rad)`` on the start straight.

        Description:
            Places the car centered on waypoint 0 aligned with the start/finish
            straightaway heading.

        Args:
            None.

        Returns:
            Tuple[float, float, float]: ``(x_m, y_m, yaw_rad)``.
        """
        return (
            float(self._centerline[0, 0]),
            float(self._centerline[0, 1]),
            float(self._headings[0]),
        )

    def world_to_pixel(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """Convert metric world coordinates ``(x_m, y_m)`` into texture pixel coordinates.

        Description:
            Applies the linear world-to-pixel transform matching ``get_world_texture``.

        Args:
            x_m (float): World x-coordinate in meters.
            y_m (float): World y-coordinate in meters.

        Returns:
            Tuple[float, float]: ``(u_px, v_px)`` pixel coordinates.
        """
        return (
            (x_m - self._min_x) * self._ppm,
            (y_m - self._min_y) * self._ppm,
        )

    def query_pose(self, x_m: float, y_m: float) -> TrackQueryResult:
        """Project a vehicle position onto the nearest track centerline point.

        Description:
            Computes signed cross-track error, normalized progress [0, 1),
            forward tangent heading, and off-track violation boolean.

        Args:
            x_m (float): Vehicle world x-coordinate in meters.
            y_m (float): Vehicle world y-coordinate in meters.

        Returns:
            TrackQueryResult: Complete geometric projection metrics.
        """
        pos = np.array([x_m, y_m], dtype=np.float64)
        deltas = self._centerline - pos
        sq_dists = np.einsum("ij,ij->i", deltas, deltas)
        nearest_idx = int(np.argmin(sq_dists))

        offset = pos - self._centerline[nearest_idx]
        signed_cte = float(np.dot(offset, self._right_normals[nearest_idx]))
        progress = float(
            self._cumulative_s[nearest_idx] / max(settings.EPSILON_SAFE_DIV, self._total_length_m)
        )
        max_allowed = self._lane_width_m * settings.SIM_OFF_TRACK_MARGIN_RATIO

        return TrackQueryResult(
            nearest_index=nearest_idx,
            cross_track_error_m=signed_cte,
            progress=progress,
            track_heading_rad=float(self._headings[nearest_idx]),
            is_off_track=abs(signed_cte) > max_allowed,
        )

    def get_world_texture(self, theme: TrackTheme) -> np.ndarray:
        """Return (or lazily render and cache) the top-down BGR track texture for a theme.

        Description:
            Draws the surrounding classroom floor, the flat indoor track mat
            surface covering the circuit corridor, crisp solid left/right
            borders, and the dashed center line at ``SIM_WORLD_PIXELS_PER_METER``.

        Args:
            theme (TrackTheme): Active color palette theme.

        Returns:
            np.ndarray: Cached top-down BGR uint8 world texture.
        """
        cached = self._texture_cache.get(theme.name)
        if cached is not None:
            return cached

        canvas = np.full(
            (self._world_h_px, self._world_w_px, settings.BGR_CHANNEL_COUNT),
            theme.floor_bgr,
            dtype=np.uint8,
        )

        # Draw wide indoor foam mat backing along the entire closed circuit
        mat_thickness_px = max(
            settings.SIM_MIN_MAT_THICKNESS_PX,
            int(
                round(
                    (self._lane_width_m + 2.0 * self._mat_outer_margin_m)
                    * self._ppm
                )
            ),
        )
        center_px = self._points_to_px_int(self._centerline)
        cv2.polylines(
            canvas,
            [center_px],
            isClosed=True,
            color=theme.mat_bgr,
            thickness=mat_thickness_px,
            lineType=cv2.LINE_AA,
        )

        # In real-scale Pink Track #4 mode, paint the continuous rectangular foam mat & off-road warning sign
        if self._real_mini_rc_mode:
            pad_px = int(round(self._mat_outer_margin_m * self._ppm))
            x0 = max(0, int(np.min(center_px[:, 0])) - pad_px)
            y0 = max(0, int(np.min(center_px[:, 1])) - pad_px)
            x1 = min(self._world_w_px - 1, int(np.max(center_px[:, 0])) + pad_px)
            y1 = min(self._world_h_px - 1, int(np.max(center_px[:, 1])) + pad_px)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), theme.mat_bgr, -1)

            # Off-road triangular warning sign outside solid borders (validates wall occlusion)
            sx_m, sy_m = settings.SIM_REAL_WARNING_SIGN_POS_M
            sign_u, sign_v = self.world_to_pixel(sx_m, sy_m)
            half_s = settings.SIM_REAL_WARNING_SIGN_SIZE_M * 0.5 * self._ppm
            tri = np.array(
                [
                    [int(round(sign_u)), int(round(sign_v - half_s))],
                    [int(round(sign_u - half_s)), int(round(sign_v + half_s))],
                    [int(round(sign_u + half_s)), int(round(sign_v + half_s))],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(canvas, tri, settings.SIM_REAL_WARNING_SIGN_WHITE_BGR, cv2.LINE_AA)
            cv2.polylines(
                canvas,
                [tri],
                isClosed=True,
                color=settings.SIM_REAL_WARNING_SIGN_RED_BGR,
                thickness=settings.SIM_REAL_WARNING_SIGN_BORDER_PX,
                lineType=cv2.LINE_AA,
            )

        # In Formula 1 Grand Prix theme, paint iconic red/white F1 rumble kerbs cleanly OUTSIDE
        # the solid white track limits so they frame every corner without disturbing lane CV!
        if theme.name == settings.SIM_THEME_F1_GRAND_PRIX:
            self._paint_f1_grand_prix_kerbs(canvas)

        # Draw crisp solid left & right track borders
        border_px = max(2, int(round(self._border_width_m * self._ppm)))
        left_px = self._points_to_px_int(self._left_border)
        right_px = self._points_to_px_int(self._right_border)
        cv2.polylines(
            canvas,
            [left_px],
            isClosed=True,
            color=theme.line_bgr,
            thickness=border_px,
            lineType=cv2.LINE_AA,
        )
        cv2.polylines(
            canvas,
            [right_px],
            isClosed=True,
            color=theme.line_bgr,
            thickness=border_px,
            lineType=cv2.LINE_AA,
        )

        # Draw dashed center line spaced accurately in metric arc-length
        dash_px = max(2, int(round(self._dash_width_m * self._ppm)))
        period = self._dash_length_m + self._dash_gap_m
        in_dash = (self._cumulative_s % period) < self._dash_length_m

        idx = 0
        while idx < self._num_pts:
            if not in_dash[idx]:
                idx += 1
                continue
            start_i = idx
            while idx < self._num_pts and in_dash[idx]:
                idx += 1
            seg_pts = center_px[start_i:idx]
            if len(seg_pts) >= 2:
                cv2.polylines(
                    canvas,
                    [seg_pts],
                    isClosed=False,
                    color=theme.line_bgr,
                    thickness=dash_px,
                    lineType=cv2.LINE_AA,
                )

        self._texture_cache[theme.name] = canvas
        return canvas

    def _paint_f1_grand_prix_kerbs(self, canvas: np.ndarray) -> None:
        """Paint alternating red and white Formula 1 apex rumble kerbs outside both track limits.

        input: canvas (np.ndarray) mutable top-down BGR world texture canvas
        output: None
        """
        kerb_offset_m = (
            self._lane_width_m * 0.5 + settings.SIM_THEME_F1_KERB_OFFSET_EXTRA_M
        )
        kerb_thick_px = max(2, int(round(settings.SIM_THEME_F1_KERB_WIDTH_M * self._ppm)))
        left_kerb_px = self._points_to_px_int(
            self._centerline - self._right_normals * kerb_offset_m
        )
        right_kerb_px = self._points_to_px_int(
            self._centerline + self._right_normals * kerb_offset_m
        )
        stripe_len = max(settings.EPSILON_SAFE_DIV, settings.SIM_THEME_F1_KERB_STRIPE_LEN_M)
        stripe_ids = np.floor(self._cumulative_s / stripe_len).astype(np.int32)
        idx = 0
        while idx < self._num_pts:
            cur_id = int(stripe_ids[idx])
            start_i = idx
            while idx < self._num_pts and int(stripe_ids[idx]) == cur_id:
                idx += 1
            end_i = min(self._num_pts, idx + 1)
            color = (
                settings.SIM_THEME_F1_KERB_RED_BGR
                if (cur_id % 2 == 0)
                else settings.SIM_THEME_F1_KERB_WHITE_BGR
            )
            if end_i - start_i >= 2:
                cv2.polylines(
                    canvas,
                    [left_kerb_px[start_i:end_i]],
                    isClosed=False,
                    color=color,
                    thickness=kerb_thick_px,
                    lineType=cv2.LINE_AA,
                )
                cv2.polylines(
                    canvas,
                    [right_kerb_px[start_i:end_i]],
                    isClosed=False,
                    color=color,
                    thickness=kerb_thick_px,
                    lineType=cv2.LINE_AA,
                )

    def _points_to_px_int(self, pts_m: np.ndarray) -> np.ndarray:
        """Convert an ``(N, 2)`` metric coordinate array to integer texture pixels.

        Description:
            Vectorized helper for OpenCV polyline rasterization.

        Args:
            pts_m (np.ndarray): Metric coordinates ``(N, 2)``.

        Returns:
            np.ndarray: Integer pixel coordinates ``(N, 2)`` (int32).
        """
        us = (pts_m[:, 0] - self._min_x) * self._ppm
        vs = (pts_m[:, 1] - self._min_y) * self._ppm
        return np.round(np.column_stack((us, vs))).astype(np.int32)

    @staticmethod
    def _build_uniform_closed_curve(
        control_pts: np.ndarray,
        num_samples: int,
    ) -> np.ndarray:
        """Interpolate a smooth closed Catmull-Rom spline and resample uniformly by arc length.

        Description:
            Guarantees C1-continuous corners and uniform waypoint spacing so
            dash intervals, cross-track error, and lap progress are exact.

        Args:
            control_pts (np.ndarray): Ordered loop control points ``(M, 2)``.
            num_samples (int): Target number of evenly spaced waypoints.

        Returns:
            np.ndarray: Uniformly spaced closed loop ``(num_samples, 2)``.
        """
        n_ctrl = len(control_pts)
        dense_per_seg = settings.SIM_SPLINE_SAMPLES_PER_SEG
        basis = np.array(settings.SIM_CATMULL_ROM_MATRIX, dtype=np.float64)
        ts = np.linspace(0.0, 1.0, dense_per_seg, endpoint=False)
        t_powers = np.column_stack((np.ones_like(ts), ts, ts * ts, ts * ts * ts))
        weights = 0.5 * (t_powers @ basis)

        dense_segments = []
        for i in range(n_ctrl):
            quad = np.vstack(
                (
                    control_pts[(i - 1) % n_ctrl],
                    control_pts[i],
                    control_pts[(i + 1) % n_ctrl],
                    control_pts[(i + 2) % n_ctrl],
                )
            )
            dense_segments.append(weights @ quad)

        dense = np.vstack(dense_segments)
        closed = np.vstack((dense, dense[0]))
        seg_d = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        cum_s = np.concatenate(([0.0], np.cumsum(seg_d)))
        total_s = float(cum_s[-1])

        target_s = np.linspace(0.0, total_s, num_samples, endpoint=False)
        xs = np.interp(target_s, cum_s, closed[:, 0])
        ys = np.interp(target_s, cum_s, closed[:, 1])
        return np.column_stack((xs, ys))
