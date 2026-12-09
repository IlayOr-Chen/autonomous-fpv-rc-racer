"""Dashed-line segment-by-segment slope, heading angle, and curvature analyzer.

Description:
    Extracts consecutive bottom-to-top dashed center-line segments and smoothed
    trajectory segments, projects them through a pinhole flat-ground model to
    remove pure perspective vanishing-point convergence, and computes exact
    ``near_slope`` (``psi_near``), ``far_slope`` (``psi_far``),
    ``curvature_delta`` (``far_slope - near_slope``), metric cross-track error,
    and lookahead coordinates for Hybrid Stanley + Pure Pursuit racing control.
"""

import math
from typing import List, Tuple

import numpy as np

from src.config import settings
from src.vision.models import LaneSegment, LaneTrackingResult, SlopeAnalysis


class SlopeAnalyzer:
    """Computes dashed-line segment slopes, ground headings, curvature, and offset.

    Description:
        Transforms bottom-to-top pixel dashed-line and centerline coordinates
        into perspective-corrected ground-plane heading angles and normalized
        lateral/curvature signals consumed by the autonomous racing controller.
    """

    @classmethod
    def analyze(
        cls,
        tracking: LaneTrackingResult,
        frame_width: int,
        frame_height: int,
        roi_y_start: int,
    ) -> SlopeAnalysis:
        """Analyze tracked dashes and lane center points into slopes and curvature.

        Description:
            Builds consecutive bottom-to-top image segments for both the
            smoothed centerline and detected center dashes, projects them onto
            a flat ground plane to compute true ``near_slope`` (``psi_near``),
            ``far_slope`` (``psi_far``), and ``curvature_delta``
            (``psi_far - psi_near``) without vanishing-point artifacts, and
            computes normalized plus metric cross-track error and lookahead.

        Args:
            tracking (LaneTrackingResult): Tracked lane and dash geometry.
            frame_width (int): Full frame width in pixels.
            frame_height (int): Full frame height in pixels.
            roi_y_start (int): Top row index of the ROI in full-frame pixels.

        Returns:
            SlopeAnalysis: Image/dash segments, near/far heading angles,
                curvature delta, normalized curvature, lateral error, ground
                trajectory points, and lookahead target coordinates.
        """
        center_pts = tracking.center_points
        dash_pts = sorted(tracking.dashed_points, key=lambda pt: pt[1], reverse=True)
        default_target = (
            frame_width // 2,
            roi_y_start + (frame_height - roi_y_start) // 2,
        )

        # Fallback cleanly to dashed points if centerline polyline is absent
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

        # Ground-plane perspective projection removes straight-lane vanishing-point bias
        center_ground = cls._project_to_ground_plane(
            points=primary_pts,
            frame_width=frame_width,
            frame_height=frame_height,
            roi_y_start=roi_y_start,
        )
        poly_near, poly_far = cls._compute_ground_headings(center_ground)

        # Prioritize direct consecutive dashed-line heading angles when enough dashes lock
        if len(dash_pts) >= settings.MIN_DASH_POINTS_FOR_SLOPE:
            dash_ground = cls._project_to_ground_plane(
                points=dash_pts,
                frame_width=frame_width,
                frame_height=frame_height,
                roi_y_start=roi_y_start,
            )
            dash_near, dash_far = cls._compute_ground_headings(dash_ground)
            w_dash = settings.DASH_SLOPE_BLEND_WEIGHT

            near_slope = w_dash * dash_near + (1.0 - w_dash) * poly_near
            # Use dash far_slope when dashes reach into upper half of active trajectory
            roi_span = max(1.0, float(primary_pts[0][1] - primary_pts[-1][1]))
            dash_reach = float(primary_pts[0][1] - dash_pts[-1][1]) / roi_span
            if dash_reach >= settings.DASH_UPPER_SPAN_THRESHOLD:
                far_slope = w_dash * dash_far + (1.0 - w_dash) * poly_far
            else:
                far_slope = poly_far
        elif len(dash_pts) >= settings.MIN_POINTS_FOR_SLOPE:
            dash_ground = cls._project_to_ground_plane(
                points=dash_pts,
                frame_width=frame_width,
                frame_height=frame_height,
                roi_y_start=roi_y_start,
            )
            dash_near, _ = cls._compute_ground_headings(dash_ground)
            w_dash = settings.DASH_SLOPE_BLEND_WEIGHT
            near_slope = w_dash * dash_near + (1.0 - w_dash) * poly_near
            far_slope = poly_far
        else:
            near_slope = poly_near
            far_slope = poly_far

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

        # Proximity-weighted fusion: ~70% near-field anchor + ~30% mid-near curve lookahead
        max_idx = len(primary_pts) - 1
        near_idx = max(
            0,
            min(max_idx, int(round(max_idx * settings.NEAR_ANCHOR_POINT_FRACTION))),
        )
        mid_idx = max(
            0,
            min(max_idx, int(round(max_idx * settings.MID_LOOKAHEAD_POINT_FRACTION))),
        )
        focus_idx = max(
            0,
            min(max_idx, int(round(max_idx * settings.LOOKAHEAD_POINT_FRACTION))),
        )

        near_pt = primary_pts[near_idx]
        mid_pt = primary_pts[mid_idx]
        target_point: Tuple[int, int] = primary_pts[focus_idx]

        half_width = max(1.0, float(frame_width) * 0.5)
        near_lateral_error = float(
            np.clip((float(near_pt[0]) - half_width) / half_width, -1.0, 1.0)
        )
        mid_lateral_error = float(
            np.clip((float(mid_pt[0]) - half_width) / half_width, -1.0, 1.0)
        )
        lateral_error = float(
            np.clip(
                settings.NEAR_FIELD_ERROR_WEIGHT * near_lateral_error
                + settings.MID_FIELD_ERROR_WEIGHT * mid_lateral_error,
                -1.0,
                1.0,
            )
        )

        cross_track_error_m = (
            float(center_ground[near_idx][1])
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
            with upward positive ``dy`` so angle 0° points straight ahead,
            <0° points left, and >0° points right.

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
    ) -> List[Tuple[float, float]]:
        """Project pixel points onto flat metric ground ``(z_fwd_m, y_lat_m)``.

        Description:
            Applies the pinhole ground-plane projection using the virtual
            horizon row and horizontal FOV so parallel straight lanes maintain
            constant lateral coordinate ``y_lat_m`` (zero false vanishing-point
            slope) while real corners produce accurate radian headings.

        Args:
            points (List[Tuple[int, int]]): Bottom-to-top image pixel coordinates.
            frame_width (int): Full frame width in pixels.
            frame_height (int): Full frame height in pixels.
            roi_y_start (int): Top pixel row of the active ROI.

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
            y_m = z_m * (float(px) - half_w) / focal_px
            ground.append((z_m, y_m))
        return ground

    @staticmethod
    def _compute_ground_headings(
        ground_points: List[Tuple[float, float]],
    ) -> Tuple[float, float]:
        """Compute near-field and far-field heading angles in radians on ground plane.

        Description:
            Calculates ``atan2(dy, dz)`` for every consecutive ground-plane
            segment and splits the list at ``NEAR_SLOPE_SPLIT_FRACTION`` into
            immediate near heading (``psi_near``) and upcoming lookahead
            heading (``psi_far``).

        Args:
            ground_points (List[Tuple[float, float]]): Bottom-to-top ``(z_m, y_m)`` points.

        Returns:
            Tuple[float, float]: ``(near_heading_rad, far_heading_rad)``.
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

        split_idx = max(1, int(round(len(headings) * settings.NEAR_SLOPE_SPLIT_FRACTION)))
        near_list = headings[:split_idx]
        far_list = headings[split_idx:] or near_list
        return (float(np.mean(near_list)), float(np.mean(far_list)))
