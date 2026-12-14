"""Typed data models exchanged across the color-agnostic vision pipeline.

Description:
    Defines immutable/structured dataclasses connecting the preprocessing,
    bottom-up lane tracking, segment-by-segment slope analysis, and Tesla AR
    overlay rendering stages.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from src.config import settings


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
    border_marking_mask: Optional[np.ndarray] = None
    roi_hsv: Optional[np.ndarray] = None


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
    rejected_border_contours: List[np.ndarray] = field(default_factory=list)
    near_dashed_valid: bool = False
    reconstructed_from_borders: bool = False
    near_dashed_points: List[Tuple[int, int]] = field(default_factory=list)
    far_preview_points: List[Tuple[int, int]] = field(default_factory=list)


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
        near_slope (float): Ground-plane heading angle ``psi_near`` (rad) in the
            lower near-field zone between the closest visible dashes.
        far_slope (float): Ground-plane heading angle ``psi_far`` (rad) in the
            upper lookahead zone before entering an upcoming corner.
        curvature (float): Signed normalized curvature in [-1.0, 1.0]
            (<0 curves left, >0 curves right).
        lateral_error (float): Proximity-weighted horizontal offset in [-1.0, 1.0].
        target_point (Tuple[int, int]): Full-frame ``(x, y)`` focus reticle point.
        near_lateral_error (float): Near-field horizontal offset right ahead of the car.
        mid_lateral_error (float): Mid-near lookahead horizontal offset for curve preview.
        curvature_delta (float): Heading change ``far_slope - near_slope`` (rad)
            measuring whether the turn is tightening or straightening out.
        dash_segments (List[LaneSegment]): Consecutive bottom-to-top dashed
            center-line segments extracted directly from detected dashes.
        ground_points (List[Tuple[float, float]]): Ground-plane projected
            ``(z_forward_m, y_lateral_m)`` trajectory points for Pure Pursuit.
        cross_track_error_m (float): Estimated near-field metric cross-track
            error in meters (>0 lane center right of car, <0 left).
    """

    segments: List[LaneSegment]
    near_slope: float
    far_slope: float
    curvature: float
    lateral_error: float
    target_point: Tuple[int, int]
    near_lateral_error: float = 0.0
    mid_lateral_error: float = 0.0
    far_lateral_error: float = 0.0
    bend_metric: float = 0.0
    curvature_delta: float = 0.0
    dash_segments: List[LaneSegment] = field(default_factory=list)
    ground_points: List[Tuple[float, float]] = field(default_factory=list)
    cross_track_error_m: float = 0.0
    near_zone_detected: bool = False
    far_zone_detected: bool = False
    near_target_point: Optional[Tuple[int, int]] = None
    far_target_point: Optional[Tuple[int, int]] = None
    near_zone_y: int = 0
    far_zone_y: int = 0
    missed_time_sec: float = 0.0
    outlier_rejected: bool = False


@dataclass(frozen=True)
class RoadBoundaryObservation:
    """Structured telemetry describing detected solid road borders and opaque wall occlusion.

    input: boundary_visible (bool), boundary_side (str), boundary_x_norm (float), boundary_slope (float), boundary_margin (float), guardrail_polylines (List[List[Tuple[int, int]]]), drivable_corridor_mask (Optional[np.ndarray]), front_wall_distance_norm (float), open_corridor_bias (float), left_border_x_norm (Optional[float]), right_border_x_norm (Optional[float])
    output: immutable RoadBoundaryObservation dataclass
    """

    boundary_visible: bool = False
    boundary_side: str = settings.BOUNDARY_SIDE_UNKNOWN
    boundary_x_norm: float = 0.0
    boundary_slope: float = 0.0
    boundary_margin: float = settings.BOUNDARY_DEFAULT_MARGIN
    guardrail_polylines: List[List[Tuple[int, int]]] = field(default_factory=list)
    drivable_corridor_mask: Optional[np.ndarray] = None
    front_wall_distance_norm: float = settings.BOUNDARY_DEFAULT_MARGIN
    open_corridor_bias: float = 0.0
    left_border_x_norm: Optional[float] = None
    right_border_x_norm: Optional[float] = None
    left_border_points: List[Tuple[int, int]] = field(default_factory=list)
    right_border_points: List[Tuple[int, int]] = field(default_factory=list)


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
    boundary: RoadBoundaryObservation = field(default_factory=RoadBoundaryObservation)
    estimated_lane_width_ratio: float = settings.PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO * 2.0
    estimated_lane_width_m: float = settings.SIM_TRACK_LANE_WIDTH_M
    road_surface_ratio: float = 1.0

    @property
    def dashed_valid(self) -> bool:
        """Return True when a valid primary dashed center-line chain is locked.

        input: none
        output: True if primary dashed tracking has >= 2 locked dashes
        """
        return bool(
            self.tracking.detected
            and len(self.tracking.dashed_points) >= settings.MIN_POINTS_FOR_SLOPE
        )

    @property
    def near_dashed_valid(self) -> bool:
        """Return True only when a valid unoccluded dash chain starts inside the Near-PID zone.

        input: none
        output: boolean Near-PID dashed tracking validity flag
        """
        if self.tracking.near_dashed_valid:
            return True
        if not self.tracking.detected or not self.tracking.dashed_points:
            return False
        roi_h = max(1, self.frame_height - self.roi_y_start)
        near_y_min = float(self.roi_y_start) + float(roi_h) * (1.0 - settings.NEAR_PID_ZONE_RATIO)
        return float(self.tracking.dashed_points[0][1]) >= near_y_min

    @property
    def drivable_corridor_mask(self) -> Optional[np.ndarray]:
        """Return the binary opaque-wall visibility mask (255 = unblocked corridor, 0 = blocked).

        input: none
        output: optional uint8 ROI drivable corridor mask array
        """
        return self.boundary.drivable_corridor_mask

    @property
    def front_wall_distance_norm(self) -> float:
        """Return normalized distance [0.0, 1.0] to the closest solid wall directly ahead.

        input: none
        output: normalized distance float (0.0 at bumper, 1.0 clear ahead)
        """
        return self.boundary.front_wall_distance_norm

    @property
    def open_corridor_bias(self) -> float:
        """Return signed open-space bias [-1.0, +1.0] inside drivable_corridor_mask (<0 left, >0 right).

        input: none
        output: signed open drivable area bias float
        """
        return self.boundary.open_corridor_bias

    @property
    def boundary_visible(self) -> bool:
        """Return True when the secondary observer detects a solid outer road border.

        input: none
        output: boolean visibility flag for solid outer road boundary
        """
        return self.boundary.boundary_visible

    @property
    def boundary_side(self) -> str:
        """Return side classification ('LEFT', 'RIGHT', or 'UNKNOWN') of the nearest solid border.

        input: none
        output: side string identifier
        """
        return self.boundary.boundary_side

    @property
    def boundary_x_norm(self) -> float:
        """Return normalized horizontal position [-1.0, 1.0] of the nearest solid boundary point.

        input: none
        output: normalized boundary x-coordinate float
        """
        return self.boundary.boundary_x_norm

    @property
    def boundary_slope(self) -> float:
        """Return orientation angle in radians of the nearest visible solid boundary.

        input: none
        output: solid boundary orientation slope in radians
        """
        return self.boundary.boundary_slope

    @property
    def boundary_margin(self) -> float:
        """Return normalized horizontal clearance [0.0, 1.0] between car center and solid border.

        input: none
        output: normalized clearance margin float before crossing the boundary
        """
        return self.boundary.boundary_margin

    @property
    def near_slope(self) -> float:
        """Return immediate near-field dashed-line heading angle in radians.

        Description:
            Direct convenience accessor forwarding ``self.slope.near_slope``
            for lateral and speed controllers.

        Args:
            None.

        Returns:
            float: Near-field heading angle ``psi_near`` in radians.
        """
        return self.slope.near_slope

    @property
    def far_slope(self) -> float:
        """Return upcoming lookahead dashed-line heading angle in radians.

        Description:
            Direct convenience accessor forwarding ``self.slope.far_slope``
            for proactive corner entry braking and steering anticipation.

        Args:
            None.

        Returns:
            float: Far-field heading angle ``psi_far`` in radians.
        """
        return self.slope.far_slope

    @property
    def curvature_delta(self) -> float:
        """Return heading change ``far_slope - near_slope`` in radians.

        Description:
            Measures whether an upcoming corner is tightening (same sign spike)
            or straightening out past an apex.

        Args:
            None.

        Returns:
            float: Signed heading delta ``Delta psi`` in radians.
        """
        return self.slope.curvature_delta

    @property
    def cross_track_error(self) -> float:
        """Return proximity-weighted normalized cross-track offset in [-1.0, 1.0].

        Description:
            Direct convenience accessor forwarding ``self.slope.lateral_error``.

        Args:
            None.

        Returns:
            float: Normalized cross-track error (>0 lane center right of car).
        """
        return self.slope.lateral_error

    @property
    def lookahead_point(self) -> Tuple[int, int]:
        """Return the full-frame lookahead target pixel coordinates.

        input: none
        output: full-frame lookahead pixel tuple (x, y)
        """
        return self.slope.target_point

    @property
    def e_near(self) -> float:
        """Return perspective-normalized near-zone lateral error in [-1.0, 1.0].

        input: none
        output: normalized near-zone lateral error float
        """
        return self.slope.near_lateral_error

    @property
    def e_far(self) -> float:
        """Return perspective-normalized far-preview lateral offset in [-1.0, 1.0].

        input: none
        output: normalized far-preview lateral error float
        """
        return self.slope.far_lateral_error

    @property
    def bend_metric(self) -> float:
        """Return upcoming bend anticipation severity in [0.0, 1.0].

        input: none
        output: non-negative bend anticipation metric float in [0.0, 1.0]
        """
        return self.slope.bend_metric

    @property
    def confidence(self) -> float:
        """Return continuous tracking confidence in [0.0, 1.0].

        input: none
        output: filtered tracking confidence float in [0.0, 1.0]
        """
        return self.tracking.confidence

    @property
    def missed_time_sec(self) -> float:
        """Return elapsed continuous seconds since the last direct lane lock.

        input: none
        output: elapsed blind duration in seconds as a float
        """
        return self.slope.missed_time_sec
