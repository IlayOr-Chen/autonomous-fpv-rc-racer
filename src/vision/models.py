"""Typed data models exchanged across the color-agnostic vision pipeline.

Description:
    Defines immutable/structured dataclasses connecting the preprocessing,
    bottom-up lane tracking, segment-by-segment slope analysis, and Tesla AR
    overlay rendering stages.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class PreprocessOutput:
    """Intermediate output of color-agnostic ROI preprocessing.

    Description:
        Bundles the cropped ROI grayscale image, road-surface mask, binary
        lane-marking mask, edge magnitude map, detected polarity string, and
        estimated road luminance.

    Args:
        roi_y_start (int): Top row index of the ROI in full-frame coordinates.
        roi_y_end (int): Bottom row index (exclusive) of the ROI in full-frame coordinates.
        roi_gray (np.ndarray): Blurred grayscale ROI image.
        roi_clahe (np.ndarray): CLAHE contrast-normalized grayscale ROI image.
        road_mask (np.ndarray): Binary mask (0/255) isolating the current track mat.
        marking_mask (np.ndarray): Binary mask (0/255) of candidate lane markings.
        edge_mask (np.ndarray): Binary mask (0/255) of combined Sobel/Canny edges.
        detected_polarity (str): Resolved polarity mode
            (``DARK_LINES_ON_LIGHT_ROAD`` or ``LIGHT_LINES_ON_DARK_ROAD``).
        road_luminance (float): Median luminance of the bottom-center road patch.
        scale_x (float): Horizontal scale factor mapping working-ROI pixels back to full frame.
        scale_y (float): Vertical scale factor mapping working-ROI pixels back to full frame.
    """

    roi_y_start: int
    roi_y_end: int
    roi_gray: np.ndarray
    roi_clahe: np.ndarray
    road_mask: np.ndarray
    marking_mask: np.ndarray
    edge_mask: np.ndarray
    detected_polarity: str
    road_luminance: float
    scale_x: float = 1.0
    scale_y: float = 1.0


@dataclass(frozen=True)
class StripObservation:
    """Single horizontal strip measurement from the bottom-up lane tracker.

    Description:
        Records full-frame coordinates of any matched left border, dashed
        center marking, right border, and fused lane center within one strip.

    Args:
        y_full (int): Vertical center of the strip in full-frame pixels.
        left_x (Optional[float]): Detected left border x-coordinate, if found.
        dash_x (Optional[float]): Detected center dash x-coordinate, if found.
        right_x (Optional[float]): Detected right border x-coordinate, if found.
        center_x (float): Fused or inferred lane center x-coordinate.
        estimated_half_width (float): Perspective lane half-width at this strip.
        confidence (float): Strip confidence in [0.0, 1.0].
    """

    y_full: int
    left_x: Optional[float]
    dash_x: Optional[float]
    right_x: Optional[float]
    center_x: float
    estimated_half_width: float
    confidence: float


@dataclass
class LaneTrackingResult:
    """Output of the bottom-up lane tracker across all horizontal ROI strips.

    Description:
        Contains smoothed lane center trajectory, reconstructed left/right
        drivable boundaries, individual detected dash points, detection flag,
        and overall tracking confidence.

    Args:
        detected (bool): True when live lane markings were locked this frame.
        using_turn_memory (bool): True when relying on hairpin turn-memory fallback.
        confidence (float): Overall tracking confidence in [0.0, 1.0].
        center_points (List[Tuple[int, int]]): Bottom-to-top smoothed centerline
            points ``(x, y)`` in full-frame pixel coordinates.
        left_boundary (List[Tuple[int, int]]): Bottom-to-top left lane boundary.
        right_boundary (List[Tuple[int, int]]): Bottom-to-top right lane boundary.
        dashed_points (List[Tuple[int, int]]): Detected center-dash points.
        observations (List[StripObservation]): Raw per-strip matched observations.
        near_border_proximity (float): Normalized near-field proximity to lane border in [0.0, 1.5].
        last_known_lane_side (float): Last known lane center direction (-1.0 left, +1.0 right, 0.0 center).
    """

    detected: bool
    using_turn_memory: bool
    confidence: float
    center_points: List[Tuple[int, int]] = field(default_factory=list)
    left_boundary: List[Tuple[int, int]] = field(default_factory=list)
    right_boundary: List[Tuple[int, int]] = field(default_factory=list)
    dashed_points: List[Tuple[int, int]] = field(default_factory=list)
    observations: List[StripObservation] = field(default_factory=list)
    near_border_proximity: float = 0.0
    last_known_lane_side: float = 0.0


@dataclass(frozen=True)
class LaneSegment:
    """Single consecutive lane trajectory segment with computed slope.

    Description:
        Represents the vector from a lower centerline point to the next upper
        centerline point together with its ``dx/dy`` slope and heading angle.

    Args:
        start (Tuple[int, int]): Lower full-frame point ``(x, y)``.
        end (Tuple[int, int]): Upper full-frame point ``(x, y)``.
        slope_dx_dy (float): Horizontal change divided by upward vertical delta.
        angle_deg (float): Heading angle in degrees (0 = straight up, <0 left, >0 right).
    """

    start: Tuple[int, int]
    end: Tuple[int, int]
    slope_dx_dy: float
    angle_deg: float


@dataclass
class SlopeAnalysis:
    """Aggregated segment-by-segment slope, curvature, and lookahead error.

    Description:
        Summarizes lane geometry into normalized signals consumed directly by
        the PID steering and adaptive speed controllers.

    Args:
        segments (List[LaneSegment]): Ordered bottom-to-top lane segments.
        near_slope (float): Mean ``dx/dy`` slope in the lower near-field zone.
        far_slope (float): Mean ``dx/dy`` slope in the upper lookahead zone.
        curvature (float): Signed normalized curvature in [-1.0, 1.0]
            (<0 curves left, >0 curves right).
        lateral_error (float): Proximity-weighted horizontal offset in [-1.0, 1.0].
        target_point (Tuple[int, int]): Full-frame ``(x, y)`` focus reticle point.
        near_lateral_error (float): Near-field horizontal offset right ahead of the car.
        mid_lateral_error (float): Mid-near lookahead horizontal offset for curve preview.
    """

    segments: List[LaneSegment]
    near_slope: float
    far_slope: float
    curvature: float
    lateral_error: float
    target_point: Tuple[int, int]
    near_lateral_error: float = 0.0
    mid_lateral_error: float = 0.0


@dataclass
class VisionResult:
    """Complete output of one pass through ``ColorAgnosticVisionPipeline``.

    Description:
        Consolidates preprocessing outputs, tracked lane geometry, slope
        metrics, polarity metadata, and per-frame compute latency.

    Args:
        frame_width (int): Input frame width in pixels.
        frame_height (int): Input frame height in pixels.
        roi_y_start (int): Top row index of the active horizon ROI.
        detected_polarity (str): Active resolved polarity mode.
        polarity_setting (str): Configured polarity setting (AUTO or manual).
        road_luminance (float): Median luminance of the sampled road surface.
        tracking (LaneTrackingResult): Bottom-up lane tracking geometry.
        slope (SlopeAnalysis): Segment-by-segment slope and curvature metrics.
        debug_mask (np.ndarray): Colorized BGR debug mask visualization of the ROI.
        processing_ms (float): End-to-end vision processing time in milliseconds.
    """

    frame_width: int
    frame_height: int
    roi_y_start: int
    detected_polarity: str
    polarity_setting: str
    road_luminance: float
    tracking: LaneTrackingResult
    slope: SlopeAnalysis
    debug_mask: np.ndarray
    processing_ms: float
