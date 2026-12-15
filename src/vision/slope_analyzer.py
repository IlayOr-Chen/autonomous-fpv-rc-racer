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
from typing import List, Optional, Tuple

import numpy as np

from src.config import settings
from src.config.settings import ChassisKinematicsProfile
from src.vision.ground_plane import GroundPlaneProjector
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
        chassis_profile: Optional[ChassisKinematicsProfile] = None,
        lane_width_ratio: Optional[float] = None,
    ) -> SlopeAnalysis:
        """Analyze chained dashes across Near, Mid, and Far Preview ROI zones using dynamic lane width and chassis profile.

        input: tracking (LaneTrackingResult), frame_width (int), frame_height (int), roi_y_start (int), camera_center_offset_pct (float), chassis_profile (Optional[ChassisKinematicsProfile]), lane_width_ratio (Optional[float])
        output: SlopeAnalysis containing perspective-normalized e_near, e_far, bend_metric, slopes, and zone targets
        """
        active_chassis = (
            chassis_profile if chassis_profile is not None else settings.SIM_CHASSIS_PROFILE
        )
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
        roi_h = max(1, frame_height - roi_y_start)
        far_zone_y = roi_y_start + int(round(float(roi_h) * settings.FAR_ZONE_Y_END_RATIO))
        near_zone_y = roi_y_start + int(round(float(roi_h) * settings.NEAR_ZONE_Y_START_RATIO))
        default_target = (
            int(round(cal_center_x)),
            roi_y_start + roi_h // 2,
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
                far_lateral_error=0.0,
                bend_metric=0.0,
                curvature_delta=0.0,
                dash_segments=[],
                ground_points=[],
                cross_track_error_m=0.0,
                near_zone_detected=False,
                far_zone_detected=False,
                near_target_point=None,
                far_target_point=None,
                near_zone_y=near_zone_y,
                far_zone_y=far_zone_y,
            )

        segments = cls._build_image_segments(primary_pts)
        dash_segments = (
            cls._build_image_segments(dash_pts)
            if len(dash_pts) >= settings.MIN_POINTS_FOR_SLOPE
            else []
        )

        # Project chained trajectory onto flat ground plane via GroundPlaneProjector homography
        active_pts = dash_pts if len(dash_pts) >= settings.MIN_DASH_POINTS_FOR_SLOPE else primary_pts
        projector = GroundPlaneProjector(
            frame_width=frame_width,
            frame_height=frame_height,
            roi_y_start=roi_y_start,
            camera_center_offset_pct=camera_center_offset_pct,
            chassis_profile=active_chassis,
        )
        center_ground = projector.project_for_controller(
            [(float(px), float(py)) for (px, py) in active_pts]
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

        # Multi-horizon ROI sampling with perspective-aware lane-width normalization
        (
            e_near,
            e_mid,
            e_far,
            near_detected,
            far_detected,
            near_target,
            far_target,
        ) = cls._sample_multi_zone_errors(
            points=active_pts,
            cal_center_x=cal_center_x,
            frame_width=frame_width,
            frame_height=frame_height,
            roi_y_start=roi_y_start,
            far_zone_y=far_zone_y,
            near_zone_y=near_zone_y,
            lane_width_ratio=lane_width_ratio,
        )

        # Anchor lateral error preserves exact frame-half scaling for consistent steering gain
        half_width = max(1.0, float(frame_width) * 0.5)
        p0_err = float(np.clip((float(active_pts[0][0]) - cal_center_x) / half_width, -1.0, 1.0))
        p1_err = (
            float(np.clip((float(active_pts[1][0]) - cal_center_x) / half_width, -1.0, 1.0))
            if len(active_pts) >= 2
            else p0_err
        )
        anchor_lateral_error = float(
            np.clip(
                settings.ANCHOR_LATERAL_PRIMARY_WEIGHT * p0_err
                + settings.ANCHOR_LATERAL_SECOND_WEIGHT * p1_err,
                -1.0,
                1.0,
            )
        )

        # Upcoming bend anticipation: combines far-vs-near lateral divergence & slope change
        divergence = abs(e_far - e_near) if (near_detected or far_detected) else 0.0
        slope_bend = min(
            1.0,
            max(abs(far_slope), abs(curvature_delta))
            / max(settings.EPSILON_SAFE_DIV, settings.BEND_SLOPE_NORMALIZER_RAD),
        )
        bend_metric = float(
            np.clip(
                settings.BEND_DIVERGENCE_WEIGHT * min(1.0, divergence)
                + settings.BEND_SLOPE_CHANGE_WEIGHT * slope_bend,
                0.0,
                1.0,
            )
        )

        max_idx = len(active_pts) - 1
        focus_idx = max(
            0,
            min(max_idx, int(round(max_idx * settings.LOOKAHEAD_POINT_FRACTION))),
        )
        target_point: Tuple[int, int] = active_pts[focus_idx]

        cross_track_error_m = (
            float(center_ground[0][1])
            if center_ground
            else anchor_lateral_error * active_chassis.lane_width_m * 0.5
        )

        return SlopeAnalysis(
            segments=segments,
            near_slope=float(near_slope),
            far_slope=float(far_slope),
            curvature=curvature,
            lateral_error=anchor_lateral_error,
            target_point=target_point,
            near_lateral_error=e_near,
            mid_lateral_error=e_mid,
            far_lateral_error=e_far,
            bend_metric=bend_metric,
            curvature_delta=float(curvature_delta),
            dash_segments=dash_segments,
            ground_points=center_ground,
            cross_track_error_m=cross_track_error_m,
            near_zone_detected=near_detected,
            far_zone_detected=far_detected,
            near_target_point=near_target,
            far_target_point=far_target,
            near_zone_y=near_zone_y,
            far_zone_y=far_zone_y,
        )

    @staticmethod
    def _perspective_normalize_x(
        x_px: float,
        y_px: float,
        cal_center_x: float,
        frame_width: int,
        frame_height: int,
        roi_y_start: int,
        lane_width_ratio: Optional[float] = None,
    ) -> float:
        """Normalize horizontal offset by dynamically adapted perspective lane half-width at row y.

        input: x_px (float), y_px (float), cal_center_x (float), frame_width (int), frame_height (int), roi_y_start (int), lane_width_ratio (Optional[float])
        output: perspective-normalized lateral error float clamped to [-1.0, 1.0]
        """
        roi_h = float(max(1, frame_height - roi_y_start))
        y_frac = float(np.clip((y_px - float(roi_y_start)) / roi_h, 0.0, 1.0))
        nominal_bottom_half = settings.PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO
        bottom_half = (
            float(
                np.clip(
                    lane_width_ratio * 0.5,
                    settings.DYNAMIC_LANE_WIDTH_RATIO_MIN * 0.5,
                    settings.DYNAMIC_LANE_WIDTH_RATIO_MAX * 0.5,
                )
            )
            if lane_width_ratio is not None
            else nominal_bottom_half
        )
        width_scale = bottom_half / max(settings.EPSILON_SAFE_DIV, nominal_bottom_half)
        top_half = settings.PERSPECTIVE_TOP_HALF_WIDTH_RATIO * width_scale
        half_w_ratio = top_half * (1.0 - y_frac) + bottom_half * y_frac
        expected_half_w = max(
            settings.MIN_RECONSTRUCTED_HALF_WIDTH_PX,
            float(frame_width) * half_w_ratio,
        )
        return float(np.clip((x_px - cal_center_x) / expected_half_w, -1.0, 1.0))

    @staticmethod
    def _evaluate_curve_x_at_y(
        points: List[Tuple[int, int]],
        target_y: float,
        frame_width: int,
        roi_y_start: int,
        frame_height: int,
    ) -> Tuple[float, float]:
        """Evaluate continuous horizontal center x(y) at a fixed vertical reference row along fitted dashes.

        input: points (List[Tuple[int, int]]), target_y (float), frame_width (int), roi_y_start (int), frame_height (int)
        output: tuple of (evaluated_x_px, clamped_eval_y_px) continuous across bottom dash exits
        """
        sorted_pts = sorted(points, key=lambda pt: pt[1])
        ys = np.array([float(pt[1]) for pt in sorted_pts], dtype=np.float64)
        xs = np.array([float(pt[0]) for pt in sorted_pts], dtype=np.float64)
        y_top = float(ys[0])
        y_bot = float(ys[-1])
        roi_h = float(max(1, frame_height - roi_y_start))
        max_extrap = roi_h * settings.FIXED_ROW_MAX_EXTRAPOLATION_RATIO
        eval_y = float(
            np.clip(
                target_y,
                max(float(roi_y_start), y_top - max_extrap),
                min(float(frame_height - 1), y_bot + max_extrap),
            )
        )
        y_span = y_bot - y_top
        if y_span < settings.FIXED_ROW_MIN_Y_SPAN_PX:
            return (float(np.mean(xs)), eval_y)

        # Inside [y_top, y_bot]: exact piecewise-linear interpolation (C0-continuous, zero quadratic overshoot).
        # Outside [y_top, y_bot]: bounded-slope local tangent extrapolation so bottom dash exits never blow up.
        if y_top <= eval_y <= y_bot:
            eval_x = float(np.interp(eval_y, ys, xs))
        elif eval_y > y_bot:
            # Extrapolate downward using local tangent of the bottom-most vertically distinct pair
            ref_idx = len(sorted_pts) - 2
            while ref_idx > 0 and abs(float(ys[-1] - ys[ref_idx])) < settings.FIXED_ROW_MIN_Y_SPAN_PX:
                ref_idx -= 1
            dy = max(1.0, float(ys[-1] - ys[ref_idx]))
            slope_dx_dy = float(
                np.clip(
                    (float(xs[-1]) - float(xs[ref_idx])) / dy,
                    -settings.FIXED_ROW_MAX_EXTRAP_SLOPE_PX,
                    settings.FIXED_ROW_MAX_EXTRAP_SLOPE_PX,
                )
            )
            eval_x = float(xs[-1]) + slope_dx_dy * (eval_y - y_bot)
        else:
            # Extrapolate upward using local tangent of the top-most vertically distinct pair
            ref_idx = 1
            while ref_idx < len(sorted_pts) - 1 and abs(float(ys[ref_idx] - ys[0])) < settings.FIXED_ROW_MIN_Y_SPAN_PX:
                ref_idx += 1
            dy = max(1.0, float(ys[ref_idx] - ys[0]))
            slope_dx_dy = float(
                np.clip(
                    (float(xs[ref_idx]) - float(xs[0])) / dy,
                    -settings.FIXED_ROW_MAX_EXTRAP_SLOPE_PX,
                    settings.FIXED_ROW_MAX_EXTRAP_SLOPE_PX,
                )
            )
            eval_x = float(xs[0]) + slope_dx_dy * (eval_y - y_top)

        clamped_x = float(np.clip(eval_x, 0.0, float(max(1, frame_width - 1))))
        return (clamped_x, eval_y)

    @classmethod
    def _sample_multi_zone_errors(
        cls,
        points: List[Tuple[int, int]],
        cal_center_x: float,
        frame_width: int,
        frame_height: int,
        roi_y_start: int,
        far_zone_y: int,
        near_zone_y: int,
        lane_width_ratio: Optional[float] = None,
    ) -> Tuple[
        float,
        float,
        float,
        bool,
        bool,
        Tuple[int, int],
        Tuple[int, int],
    ]:
        """Sample continuous perspective-normalized lateral errors at fixed Near, Mid, and Far reference rows.

        input: points (List[Tuple[int, int]]), cal_center_x (float), frame_width (int), frame_height (int), roi_y_start (int), far_zone_y (int), near_zone_y (int), lane_width_ratio (Optional[float])
        output: tuple of (e_near, e_mid, e_far, near_detected, far_detected, near_target, far_target)
        """
        near_pts = [pt for pt in points if pt[1] >= near_zone_y]
        far_pts = [pt for pt in points if pt[1] < far_zone_y]

        near_detected = len(near_pts) > 0
        far_detected = len(far_pts) > 0 or (
            len(points) >= settings.MIN_POINTS_FOR_SLOPE and points[-1][1] < near_zone_y
        )

        roi_h = float(max(1, frame_height - roi_y_start))
        near_ref_y = float(roi_y_start) + roi_h * settings.FIXED_NEAR_REF_ROW_RATIO
        mid_ref_y = float(roi_y_start) + roi_h * settings.FIXED_MID_REF_ROW_RATIO
        far_ref_y = float(roi_y_start) + roi_h * settings.FIXED_FAR_REF_ROW_RATIO

        # Evaluate fitted continuous dash curve at fixed rows so bottom dash exits never jump e_near
        near_x, near_y = cls._evaluate_curve_x_at_y(
            points=points,
            target_y=near_ref_y,
            frame_width=frame_width,
            roi_y_start=roi_y_start,
            frame_height=frame_height,
        )
        near_target = (int(round(near_x)), int(round(near_y)))
        e_near = cls._perspective_normalize_x(
            near_x, near_y, cal_center_x, frame_width, frame_height, roi_y_start, lane_width_ratio
        )

        mid_x, mid_y = cls._evaluate_curve_x_at_y(
            points=points,
            target_y=mid_ref_y,
            frame_width=frame_width,
            roi_y_start=roi_y_start,
            frame_height=frame_height,
        )
        e_mid = cls._perspective_normalize_x(
            mid_x, mid_y, cal_center_x, frame_width, frame_height, roi_y_start, lane_width_ratio
        )

        far_x, far_y = cls._evaluate_curve_x_at_y(
            points=points,
            target_y=far_ref_y,
            frame_width=frame_width,
            roi_y_start=roi_y_start,
            frame_height=frame_height,
        )
        far_target = (int(round(far_x)), int(round(far_y)))
        e_far = cls._perspective_normalize_x(
            far_x, far_y, cal_center_x, frame_width, frame_height, roi_y_start, lane_width_ratio
        )

        return (e_near, e_mid, e_far, near_detected, far_detected, near_target, far_target)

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
