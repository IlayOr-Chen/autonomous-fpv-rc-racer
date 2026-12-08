"""Segment-by-segment slope, heading angle, and road curvature analyzer.

Description:
    Computes consecutive vertical slice slopes (``dx/dy``) along the tracked
    lane centerline, separates immediate near-field heading from upcoming
    far-field road curvature, and outputs normalized ``lateral_error`` and
    ``curvature`` signals in [-1.0, 1.0] for the autonomous PID and adaptive
    speed controllers.
"""

import math
from typing import List, Tuple

import numpy as np

from src.config import settings
from src.vision.models import LaneSegment, LaneTrackingResult, SlopeAnalysis


class SlopeAnalyzer:
    """Computes segment-by-segment slopes, curvature, and lookahead offset.

    Description:
        Transforms bottom-to-top pixel centerline points into physically
        meaningful directional slopes and normalized control errors.
    """

    @staticmethod
    def analyze(
        tracking: LaneTrackingResult,
        frame_width: int,
        frame_height: int,
        roi_y_start: int,
    ) -> SlopeAnalysis:
        """Analyze tracked lane center points into segment slopes and curvature.

        Description:
            Calculates ``dx/dy`` (with positive ``dy`` upward) for every
            consecutive pair of centerline points, aggregates near-field and
            far-field slopes, computes normalized signed curvature, and selects
            the lookahead steering target point.

        Args:
            tracking (LaneTrackingResult): Tracked lane geometry.
            frame_width (int): Full frame width in pixels.
            frame_height (int): Full frame height in pixels.
            roi_y_start (int): Top row index of the ROI in full-frame pixels.

        Returns:
            SlopeAnalysis: Segment slopes, near/far slopes, curvature, lateral
                error, and lookahead target coordinates.
        """
        center_pts = tracking.center_points
        default_target = (
            frame_width // 2,
            roi_y_start + (frame_height - roi_y_start) // 2,
        )

        if len(center_pts) < settings.MIN_POINTS_FOR_SLOPE:
            return SlopeAnalysis(
                segments=[],
                near_slope=0.0,
                far_slope=0.0,
                curvature=0.0,
                lateral_error=0.0,
                target_point=default_target,
            )

        segments: List[LaneSegment] = []
        for idx in range(len(center_pts) - 1):
            p0 = center_pts[idx]
            p1 = center_pts[idx + 1]
            dx = float(p1[0] - p0[0])
            # Image y grows downward; upward travel toward horizon is positive dy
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

        split_idx = max(1, int(round(len(segments) * settings.NEAR_SLOPE_SPLIT_FRACTION)))
        near_slopes = [seg.slope_dx_dy for seg in segments[:split_idx]]
        far_slopes = [seg.slope_dx_dy for seg in segments[split_idx:]] or near_slopes

        near_slope = float(np.mean(near_slopes))
        far_slope = float(np.mean(far_slopes))
        slope_delta = far_slope - near_slope

        raw_curvature = (
            settings.CURVATURE_SLOPE_WEIGHT * far_slope
            + settings.CURVATURE_DELTA_WEIGHT * slope_delta
        )
        curvature = float(
            np.clip(
                raw_curvature / settings.MAX_CURVATURE_NORMALIZER,
                -1.0,
                1.0,
            )
        )

        # Proximity-weighted fusion: ~70% near-field anchor + ~30% mid-near curve lookahead
        max_idx = len(center_pts) - 1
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

        near_pt = center_pts[near_idx]
        mid_pt = center_pts[mid_idx]
        target_point: Tuple[int, int] = center_pts[focus_idx]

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

        return SlopeAnalysis(
            segments=segments,
            near_slope=near_slope,
            far_slope=far_slope,
            curvature=curvature,
            lateral_error=lateral_error,
            target_point=target_point,
            near_lateral_error=near_lateral_error,
            mid_lateral_error=mid_lateral_error,
        )
