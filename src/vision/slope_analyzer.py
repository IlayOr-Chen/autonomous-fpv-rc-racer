"""Dashed-line segment-by-segment slope, heading angle, and curvature analyzer.

Description:
    Computes exact consecutive bottom-up dash segment slopes
    ``theta_i = atan2(dx, dy)`` (with strictly positive upward ``dy = y_i - y_{i+1}``
    so 0 = straight, >0 = right, <0 = left), prioritizes the closest 1–3 dash
    segments as ``near_slope`` for primary steering, isolates upper dash segments
    as ``far_slope`` for pre-turn braking, computes ``curvature_delta``,
    ``lateral_error`` from the calibrated camera center, and ground-plane
    projected coordinates for Pure Pursuit geometry.
"""

import math
from typing import List, Tuple

import numpy as np

from src.config import settings
from src.vision.models import LaneSegment, LaneTrackingResult, SlopeAnalysis


class SlopeAnalyzer:
    """Computes dashed-line segment slopes, near/far angles, curvature, and offset.

    Description:
        Transforms bottom-to-top chained center dashes into verified segment
        slope angles, near-dominant lateral error relative to calibrated camera
        center, and ground-plane projected lookahead coordinates.
    """

    @classmethod
    def analyze(
        cls,
        tracking: LaneTrackingResult,
        frame_width: int,
        frame_height: int,
        roi_y_start: int,
        camera_center_offset_pct: float = settings.DEFAULT_CAMERA_CENTER_OFFSET_PCT,
    ) -> SlopeAnalysis:
        """Analyze chained center dashes into near/far slopes, delta, and lateral offset.

        Description:
            Builds consecutive bottom-to-top segments for ``center_points`` and
            ``dashed_points``. Uses ground-plane projected headings to separate
            true road heading from pinhole lateral convergence, heavily weighting
            the closest 1–3 dash segments for ``near_slope`` (primary steering)
            and upper dash segments for ``far_slope`` (pre-turn braking), and
            computes ``lateral_error`` from the closest anchor dashes relative
            to the calibrated camera center.

        Args:
            tracking (LaneTrackingResult): Tracked dashed-line geometry.
            frame_width (int): Full frame width in pixels.
            frame_height (int): Full frame height in pixels.
            roi_y_start (int): Top row index of the ROI in full-frame pixels.
            camera_center_offset_pct (float): Calibrated camera center offset (%).

        Returns:
            SlopeAnalysis: Segments, near/far heading angles, curvature delta,
                normalized curvature, lateral error, ground points, and lookahead.
        """
        center_pts = tracking.center_points
        dash_pts = sorted(tracking.dashed_points, key=lambda pt: pt[1], reverse=True)
        center_frac = 0.5 + (camera_center_offset_pct / settings.PERCENT_SCALE)
        cal_center_x = float(frame_width) * float(
            np.clip(
                center_frac,
                settings.CAMERA_CENTER_FRACTION_MIN,
                settings.CAMERA_CENTER_FRACTION_MAX,
            )
        )
        default_target = (
            int(round(cal_center_x)),
            roi_y_start + (frame_height - roi_y_start) // 2,
        )

        primary_pts = center_pts if len(center_pts) >= settings.MIN_POINTS_FOR_SLOPE else dash_pts
        if len(primary_pts) < settings.MIN_POINTS_FOR_SLOPE:
            return SlopeAnalysis(
                segments=[],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=default_target,
                near_lateral_error=0.0,
                mid_lateral_error=0.0,
                curvature_delta=0.0,
                dash_segments=[],
                ground_points=[],
                cross_track_error_m=0.0,
            )

        segments = cls._build_image_segments(primary_pts)
        dash_segments = (
            cls._build_image_segments(dash_pts)
            if len(dash_pts) >= settings.MIN_POINTS_FOR_SLOPE
            else []
        )

        # Project chained trajectory onto flat ground plane to remove vanishing-point bias
        active_pts = dash_pts if len(dash_pts) >= settings.MIN_DASH_POINTS_FOR_SLOPE else primary_pts
        center_ground = cls._project_to_ground_plane(
            points=active_pts,
            frame_width=frame_width,
            frame_height=frame_height,
            roi_y_start=roi_y_start,
            cal_center_x=cal_center_x,
        )
        near_slope, far_slope = cls._compute_weighted_near_far_headings(center_ground)

        curvature_delta = far_slope - near_slope
        raw_curvature = (
            settings.CURVATURE_SLOPE_WEIGHT * far_slope
            + settings.CURVATURE_DELTA_WEIGHT * curvature_delta
        )
        curvature = float(
            np.clip(
                raw_curvature / settings.GROUND_HEADING_CURVATURE_NORMALIZER,
                -1.0,
                1.0,
            )
        )

        # Near-anchor lateral error from closest dash P_0 (75%) + P_1 (25%) vs calibrated center
        half_width = max(1.0, float(frame_width) * 0.5)
        p0_err = float(np.clip((float(active_pts[0][0]) - cal_center_x) / half_width, -1.0, 1.0))
        p1_err = (
            float(np.clip((float(active_pts[1][0]) - cal_center_x) / half_width, -1.0, 1.0))
            if len(active_pts) >= 2
            else p0_err
        )
        near_lateral_error = float(
            np.clip(
                settings.ANCHOR_LATERAL_PRIMARY_WEIGHT * p0_err
                + settings.ANCHOR_LATERAL_SECOND_WEIGHT * p1_err,
                -1.0,
                1.0,
            )
        )

        max_idx = len(active_pts) - 1
        mid_idx = max(
            0,
            min(max_idx, int(round(max_idx * settings.MID_LOOKAHEAD_POINT_FRACTION))),
        )
        focus_idx = max(
            0,
            min(max_idx, int(round(max_idx * settings.LOOKAHEAD_POINT_FRACTION))),
        )
        mid_lateral_error = float(
            np.clip((float(active_pts[mid_idx][0]) - cal_center_x) / half_width, -1.0, 1.0)
        )
        target_point: Tuple[int, int] = active_pts[focus_idx]

        # Primary lateral_error stays strictly anchored to closest near dashes (no far-curve pull!)
        lateral_error = near_lateral_error
        cross_track_error_m = (
            float(center_ground[0][1])
            if center_ground
            else lateral_error * settings.SIM_TRACK_LANE_WIDTH_M * 0.5
        )

        return SlopeAnalysis(
            segments=segments,
            near_slope=float(near_slope),
            far_slope=float(far_slope),
            curvature=curvature,
            lateral_error=lateral_error,
            target_point=target_point,
            near_lateral_error=near_lateral_error,
            mid_lateral_error=mid_lateral_error,
            curvature_delta=float(curvature_delta),
            dash_segments=dash_segments,
            ground_points=center_ground,
            cross_track_error_m=cross_track_error_m,
        )

    @staticmethod
    def _build_image_segments(points: List[Tuple[int, int]]) -> List[LaneSegment]:
        """Compute consecutive bottom-to-top image-space segments and ``dx/dy`` slopes.

        Description:
            Constructs a ``LaneSegment`` for each adjacent pair ``(p0, p1)``
            with strictly positive upward ``dy = p0[1] - p1[1]`` so angle 0 deg
            points straight ahead, <0 deg left, and >0 deg right.

        Args:
            points (List[Tuple[int, int]]): Bottom-to-top pixel points ``(x, y)``.

        Returns:
            List[LaneSegment]: Ordered list of trajectory segments.
        """
        segments: List[LaneSegment] = []
        for idx in range(len(points) - 1):
            p0 = points[idx]
            p1 = points[idx + 1]
            dx = float(p1[0] - p0[0])
            dy = max(1.0, float(p0[1] - p1[1]))
            slope = dx / dy
            angle_deg = math.degrees(math.atan2(dx, dy))
            segments.append(
                LaneSegment(
                    start=p0,
                    end=p1,
                    slope_dx_dy=slope,
                    angle_deg=angle_deg,
                )
            )
        return segments

    @staticmethod
    def _project_to_ground_plane(
        points: List[Tuple[int, int]],
        frame_width: int,
        frame_height: int,
        roi_y_start: int,
        cal_center_x: float,
    ) -> List[Tuple[float, float]]:
        """Project pixel points onto flat metric ground ``(z_fwd_m, y_lat_m)``.

        Description:
            Applies pinhole ground-plane projection centered at ``cal_center_x``
            so parallel straight lanes have zero false perspective slope while
            curving dashes produce accurate radian heading angles.

        Args:
            points (List[Tuple[int, int]]): Bottom-to-top image pixel coordinates.
            frame_width (int): Full frame width in pixels.
            frame_height (int): Full frame height in pixels.
            roi_y_start (int): Top pixel row of the active ROI.
            cal_center_x (float): Calibrated horizontal center in pixels.

        Returns:
            List[Tuple[float, float]]: Ordered ``(z_forward_m, y_lateral_m)`` points.
        """
        half_w = max(1.0, float(frame_width) * 0.5)
        half_fov_rad = math.radians(settings.SIM_CAMERA_HFOV_DEG * 0.5)
        focal_px = half_w / max(settings.SIM_MIN_RAY_TAN, math.tan(half_fov_rad))
        virtual_horizon = min(
            float(frame_height) * settings.GROUND_HORIZON_RATIO,
            float(roi_y_start) - settings.GROUND_HORIZON_MIN_GAP_PX,
        )
        cam_h = settings.SIM_CAMERA_HEIGHT_M

        ground: List[Tuple[float, float]] = []
        for px, py in points:
            dv = max(settings.GROUND_MIN_HORIZON_DELTA_PX, float(py) - virtual_horizon)
            z_m = (cam_h * focal_px) / dv
            y_m = z_m * (float(px) - cal_center_x) / focal_px
            ground.append((z_m, y_m))
        return ground

    @staticmethod
    def _compute_weighted_near_far_headings(
        ground_points: List[Tuple[float, float]],
    ) -> Tuple[float, float]:
        """Compute exponentially near-weighted ``near_slope`` and upper ``far_slope``.

        Description:
            Calculates ``atan2(dy, dz)`` for every consecutive dash segment,
            heavily weights the closest 1–3 segments for ``near_slope`` (so the
            closest dashes directly ahead dominate steering), and averages the
            upper segments for ``far_slope`` (upcoming corner preview).

        Args:
            ground_points (List[Tuple[float, float]]): Bottom-to-top ``(z_m, y_m)`` points.

        Returns:
            Tuple[float, float]: ``(near_slope_rad, far_slope_rad)``.
        """
        if len(ground_points) < settings.MIN_POINTS_FOR_SLOPE:
            return (0.0, 0.0)

        headings: List[float] = []
        for idx in range(len(ground_points) - 1):
            z0, y0 = ground_points[idx]
            z1, y1 = ground_points[idx + 1]
            dz = max(settings.GROUND_MIN_DZ_M, z1 - z0)
            dy = y1 - y0
            headings.append(math.atan2(dy, dz))

        n_seg = len(headings)
        split_idx = max(
            1,
            min(
                settings.NEAR_SLOPE_MAX_SEGMENTS,
                int(round(float(n_seg) * settings.NEAR_SLOPE_SPLIT_FRACTION)),
            ),
        )
        near_list = headings[:split_idx]
        far_list = headings[split_idx:] or near_list

        # Exponential proximity weighting: closest segment P0->P1 gets highest authority
        weights = [settings.NEAR_SLOPE_DECAY_WEIGHT ** i for i in range(len(near_list))]
        near_slope = float(
            sum(w * h for w, h in zip(weights, near_list))
            / max(settings.EPSILON_SAFE_DIV, sum(weights))
        )
        far_slope = float(np.mean(far_list))
        return (near_slope, far_slope)
