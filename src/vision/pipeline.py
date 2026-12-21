"""End-to-end color-agnostic computer vision pipeline orchestrator.

Description:
    Connects ``ColorAgnosticPreprocessor``, ``BottomUpLaneTracker``, and
    ``SlopeAnalyzer`` into a single stateful real-time pipeline producing
    ``VisionResult`` outputs and colorized CV debug masks.
"""

from dataclasses import replace
import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config import TunableProfile, settings
from src.config.settings import ChassisKinematicsProfile
from src.vision.boundary_observer import RoadBoundaryObserver
from src.vision.lane_filter import TemporalLaneFilter
from src.vision.lane_tracker import BottomUpLaneTracker
from src.vision.models import (
    LaneTrackingResult,
    PreprocessOutput,
    RoadBoundaryObservation,
    VisionResult,
)
from src.vision.preprocessor import ColorAgnosticPreprocessor
from src.vision.slope_analyzer import SlopeAnalyzer


class ColorAgnosticVisionPipeline:
    """Orchestrates ROI preprocessing, bottom-up lane tracking, and slope analysis.

    Description:
        Runs the identical vision algorithm across live RTSP feeds, local FPV
        videos in ``data/``, and all simulator track color themes without
        hardcoded RGB/HSV thresholds.

    Args:
        profile (Optional[TunableProfile]): Initial tunable vision profile.
    """

    def __init__(self, profile: Optional[TunableProfile] = None) -> None:
        """Initialize vision pipeline sub-components.

        Description:
            Instantiates preprocessor, bottom-up strip tracker, and slope
            analyzer sharing the active ``TunableProfile``.

        Args:
            profile (Optional[TunableProfile]): Optional initial profile.

        Returns:
            None.
        """
        self._profile: TunableProfile = profile if profile is not None else TunableProfile()
        self._preprocessor: ColorAgnosticPreprocessor = ColorAgnosticPreprocessor(
            self._profile
        )
        self._boundary_observer: RoadBoundaryObserver = RoadBoundaryObserver()
        self._tracker: BottomUpLaneTracker = BottomUpLaneTracker()
        self._lane_filter: TemporalLaneFilter = TemporalLaneFilter()
        self._is_live_rc_source: bool = False
        self._chassis: ChassisKinematicsProfile = settings.SIM_CHASSIS_PROFILE
        self._dynamic_lane_width_ratio: float = settings.PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO * 2.0
        self._dynamic_lane_width_m: float = self._chassis.lane_width_m

    @property
    def chassis_profile(self) -> ChassisKinematicsProfile:
        """Return active physical chassis kinematics profile for vision ground projection.

        input: none
        output: ChassisKinematicsProfile dataclass
        """
        return self._chassis

    @property
    def estimated_lane_width_ratio(self) -> float:
        """Return current EMA-adapted normalized bottom lane width ratio.

        input: none
        output: normalized lane width ratio float
        """
        return self._dynamic_lane_width_ratio

    @property
    def estimated_lane_width_m(self) -> float:
        """Return current EMA-adapted physical lane width estimate in meters.

        input: none
        output: estimated lane width float in meters
        """
        return self._dynamic_lane_width_m

    @property
    def profile(self) -> TunableProfile:
        """Return the currently active tunable vision profile.

        Description:
            Exposes active vision parameters for inspection or serialization.

        Args:
            None.

        Returns:
            TunableProfile: Active parameter profile.
        """
        return self._profile

    def configure_source_roi(self, is_live_rc: bool) -> float:
        """Select lowered red ROI horizon and physical chassis profile for Live RC camera vs simulator.

        input: is_live_rc (bool) True when connected to the physical RC car RTSP camera
        output: active vertical ROI top crop ratio float
        """
        self._is_live_rc_source = bool(is_live_rc)
        if self._is_live_rc_source:
            active_ratio = (
                self._profile.real_roi_top_ratio
                if abs(self._profile.real_roi_top_ratio - settings.DEFAULT_REAL_ROI_TOP_RATIO)
                > settings.EPSILON_SAFE_DIV
                else self._profile.real_car_roi_top_ratio
            )
            self._preprocessor.set_roi_top_override(active_ratio)
            self._chassis = replace(
                settings.REAL_CHASSIS_PROFILE,
                wheelbase_m=self._profile.real_wheelbase_m,
            )
        else:
            active_ratio = self._profile.sim_roi_top_ratio
            self._preprocessor.set_roi_top_override(active_ratio)
            self._chassis = settings.SIM_CHASSIS_PROFILE
        self._dynamic_lane_width_ratio = settings.PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO * 2.0
        self._dynamic_lane_width_m = self._chassis.lane_width_m
        return active_ratio

    def update_profile(self, profile: TunableProfile) -> None:
        """Apply updated live tuning parameters to all vision stages.

        input: profile (TunableProfile) validated tunable parameter profile
        output: None
        """
        roi_changed = (
            abs(profile.roi_top_ratio - self._profile.roi_top_ratio)
            > settings.EPSILON_SAFE_DIV
        )
        self._profile = profile
        self._preprocessor.update_profile(profile)
        if self._is_live_rc_source:
            self._chassis = replace(
                settings.REAL_CHASSIS_PROFILE,
                wheelbase_m=profile.real_wheelbase_m,
            )
            if not roi_changed:
                active_real = (
                    profile.real_roi_top_ratio
                    if abs(profile.real_roi_top_ratio - settings.DEFAULT_REAL_ROI_TOP_RATIO)
                    > settings.EPSILON_SAFE_DIV
                    else profile.real_car_roi_top_ratio
                )
                self._preprocessor.set_roi_top_override(active_real)
        elif not roi_changed:
            self._preprocessor.set_roi_top_override(profile.sim_roi_top_ratio)

    def reset(self) -> None:
        """Clear temporal tracking, lane filter, dynamic lane width EMA, and polarity hysteresis state.

        input: none
        output: None
        """
        self._preprocessor.reset()
        self._boundary_observer.reset()
        self._tracker.reset()
        self._lane_filter.reset()
        self._dynamic_lane_width_ratio = settings.PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO * 2.0
        self._dynamic_lane_width_m = self._chassis.lane_width_m

    def process(
        self,
        frame_bgr: np.ndarray,
        dt: Optional[float] = None,
        build_debug_mask: bool = True,
    ) -> VisionResult:
        """Process one BGR camera frame through preprocessing, multi-zone tracking, and temporal filtering.

        input: frame_bgr (np.ndarray), dt (Optional[float]) elapsed seconds, build_debug_mask (bool) whether to build BGR debug visualization
        output: VisionResult with filtered multi-zone geometry, confidence, and optional debug mask
        """
        if (
            frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
            or frame_bgr.ndim not in (2, 3)
            or frame_bgr.shape[0] <= 0
            or frame_bgr.shape[1] <= 0
        ):
            raise ValueError("Input frame must be a non-empty 2D or 3D NumPy image array.")

        if frame_bgr.dtype != np.uint8:
            clean_frame = np.nan_to_num(
                frame_bgr,
                nan=0.0,
                posinf=float(settings.BINARY_MASK_MAX_VAL),
                neginf=0.0,
            )
            frame_bgr = np.clip(
                clean_frame,
                0.0,
                float(settings.BINARY_MASK_MAX_VAL),
            ).astype(np.uint8)
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        elif frame_bgr.shape[2] > settings.BGR_CHANNEL_COUNT:
            frame_bgr = frame_bgr[:, :, : settings.BGR_CHANNEL_COUNT]

        t0 = time.perf_counter()
        height, width = frame_bgr.shape[:2]
        if dt is not None and math.isfinite(float(dt)) and float(dt) > 0.0:
            step_dt = float(dt)
        else:
            step_dt = settings.SIM_DT_SEC

        pre = self._preprocessor.process(frame_bgr, compute_edges=build_debug_mask)
        # 1. Detect solid outer road borders FIRST with temporal smoothing & build opaque-wall occlusion mask
        boundary = self._boundary_observer.observe_tracked(
            pre=pre,
            frame_width=width,
            camera_center_offset_pct=self._profile.camera_center_offset_pct,
        )
        # 2. Extract and chain dashes strictly INSIDE the unblocked drivable corridor using temporal prior
        prior_x_norm = self._lane_filter.get_predicted_prior(dt=step_dt)
        raw_tracking = self._tracker.track(
            pre=pre,
            frame_width=width,
            camera_center_offset_pct=self._profile.camera_center_offset_pct,
            drivable_corridor_mask=boundary.drivable_corridor_mask,
            boundary=boundary,
            prior_center_x_norm=prior_x_norm,
            chassis_profile=self._chassis,
            lane_width_ratio=self._dynamic_lane_width_ratio,
            extract_rejected_contours=build_debug_mask,
        )
        # 3. Dynamically adapt local lane width EMA and lock verified track surface fingerprint
        if (
            raw_tracking.near_dashed_valid
            and not raw_tracking.reconstructed_from_borders
            and len(raw_tracking.dashed_points) >= settings.MIN_POINTS_FOR_SLOPE
        ):
            self._preprocessor.confirm_track_surface()
        self._update_dynamic_lane_width(
            boundary=boundary,
            tracking=raw_tracking,
            frame_width=width,
        )
        active_chassis = replace(self._chassis, lane_width_m=self._dynamic_lane_width_m)
        raw_slope = SlopeAnalyzer.analyze(
            tracking=raw_tracking,
            frame_width=width,
            frame_height=height,
            roi_y_start=pre.roi_y_start,
            camera_center_offset_pct=self._profile.camera_center_offset_pct,
            chassis_profile=active_chassis,
            lane_width_ratio=self._dynamic_lane_width_ratio,
        )
        tracking, slope = self._lane_filter.update(
            tracking=raw_tracking,
            slope=raw_slope,
            dt=step_dt,
        )
        debug_mask = (
            self._build_debug_mask(pre, boundary.drivable_corridor_mask)
            if build_debug_mask
            else np.zeros((1, 1, settings.BGR_CHANNEL_COUNT), dtype=np.uint8)
        )
        road_sample = pre.road_mask[:: settings.VISION_DEBUG_STRIDE, :: settings.VISION_DEBUG_STRIDE]
        road_surface_ratio = (
            float(np.count_nonzero(road_sample)) / float(max(1, road_sample.size))
            if road_sample.size > 0
            else 0.0
        )
        elapsed_ms = (time.perf_counter() - t0) * settings.MS_PER_SECOND

        return VisionResult(
            frame_width=width,
            frame_height=height,
            roi_y_start=pre.roi_y_start,
            detected_polarity=pre.detected_polarity,
            polarity_setting=self._profile.polarity_mode,
            road_luminance=pre.road_luminance,
            tracking=tracking,
            slope=slope,
            debug_mask=debug_mask,
            processing_ms=elapsed_ms,
            boundary=boundary,
            estimated_lane_width_ratio=self._dynamic_lane_width_ratio,
            estimated_lane_width_m=self._dynamic_lane_width_m,
            road_surface_ratio=road_surface_ratio,
        )

    def _update_dynamic_lane_width(
        self,
        boundary: RoadBoundaryObservation,
        tracking: LaneTrackingResult,
        frame_width: int,
    ) -> None:
        """Update bounded EMA lane width ONLY when BOTH left and right solid borders are simultaneously visible.

        input: boundary (RoadBoundaryObservation), tracking (LaneTrackingResult), frame_width (int)
        output: None
        """
        del tracking, frame_width
        if (
            not boundary.boundary_visible
            or boundary.left_border_x_norm is None
            or boundary.right_border_x_norm is None
            or boundary.right_border_x_norm
            <= (boundary.left_border_x_norm + settings.BOUNDARY_MIN_SEPARATION_NORM)
        ):
            return

        # Both solid borders visible: full width in image fraction = 0.5 * (x_right_norm - x_left_norm)
        measured_ratio = 0.5 * (boundary.right_border_x_norm - boundary.left_border_x_norm)
        if not (
            settings.DYNAMIC_LANE_WIDTH_RATIO_MIN
            <= measured_ratio
            <= settings.DYNAMIC_LANE_WIDTH_RATIO_MAX
        ):
            return

        alpha = settings.DYNAMIC_LANE_WIDTH_EMA_ALPHA
        self._dynamic_lane_width_ratio = (
            (1.0 - alpha) * self._dynamic_lane_width_ratio + alpha * measured_ratio
        )
        nominal_ratio = settings.PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO * 2.0
        scale = self._dynamic_lane_width_ratio / max(settings.EPSILON_SAFE_DIV, nominal_ratio)
        clamped_scale = max(
            settings.DYNAMIC_LANE_WIDTH_MIN_SCALE,
            min(settings.DYNAMIC_LANE_WIDTH_MAX_SCALE, scale),
        )
        self._dynamic_lane_width_m = self._chassis.lane_width_m * clamped_scale

    _DEBUG_PALETTE: Optional[np.ndarray] = None

    @classmethod
    def _get_debug_palette(cls) -> np.ndarray:
        """Return a cached 16-entry BGR lookup table mapping 4-bit mask codes to debug colors.

        input: cls (type)
        output: (16, 3) uint8 numpy array mapping (road|edge|blocked|mark) bitmasks to BGR colors
        """
        if cls._DEBUG_PALETTE is not None:
            return cls._DEBUG_PALETTE
        lut = np.zeros(
            (settings.DEBUG_MASK_PALETTE_SIZE, settings.BGR_CHANNEL_COUNT),
            dtype=np.uint8,
        )
        for code in range(settings.DEBUG_MASK_PALETTE_SIZE):
            road = bool(code & settings.DEBUG_MASK_BIT_ROAD)
            edge = bool(code & settings.DEBUG_MASK_BIT_EDGE)
            blocked = bool(code & settings.DEBUG_MASK_BIT_BLOCKED)
            mark = bool(code & settings.DEBUG_MASK_BIT_MARKING)
            color: Tuple[int, int, int] = (0, 0, 0)
            if road:
                color = settings.COLOR_DEBUG_ROAD_BGR
                if edge:
                    color = settings.COLOR_DEBUG_EDGE_BGR
            if blocked:
                color = settings.COLOR_DEBUG_BLOCKED_BGR
            if mark:
                color = settings.COLOR_DEBUG_MARKING_BGR
            lut[code] = color
        cls._DEBUG_PALETTE = lut
        return lut

    @classmethod
    def _build_debug_mask(
        cls,
        pre: PreprocessOutput,
        drivable_corridor_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compose a color-coded BGR debug visualization via a compact 4-bit palette lookup.

        input: pre (PreprocessOutput), drivable_corridor_mask (Optional[np.ndarray])
        output: colorized BGR debug image suitable for HUD picture-in-picture overlay
        """
        roi_h, roi_w = pre.marking_mask.shape[:2]
        stride = (
            settings.VISION_DEBUG_STRIDE
            if roi_w > int(settings.VISION_REF_WIDTH_PX)
            else 1
        )
        road_s = pre.road_mask[::stride, ::stride]
        mark_s = pre.marking_mask[::stride, ::stride]
        code = np.bitwise_and(road_s, np.uint8(settings.DEBUG_MASK_BIT_ROAD))
        if pre.edge_mask.size > 0:
            edge_s = (
                pre.edge_mask
                if pre.edge_mask.shape[:2] == road_s.shape[:2]
                else pre.edge_mask[::stride, ::stride]
            )
            if edge_s.shape[:2] == road_s.shape[:2]:
                np.bitwise_or(
                    code,
                    np.bitwise_and(edge_s, np.uint8(settings.DEBUG_MASK_BIT_EDGE)),
                    out=code,
                )
        if (
            drivable_corridor_mask is not None
            and drivable_corridor_mask.shape[:2] == (roi_h, roi_w)
        ):
            corridor_s = drivable_corridor_mask[::stride, ::stride]
            blocked_bit = np.bitwise_and(
                np.bitwise_not(corridor_s),
                np.uint8(settings.DEBUG_MASK_BIT_BLOCKED),
            )
            np.bitwise_or(code, blocked_bit, out=code)
        np.bitwise_or(
            code,
            np.bitwise_and(mark_s, np.uint8(settings.DEBUG_MASK_BIT_MARKING)),
            out=code,
        )
        debug_bgr = cls._get_debug_palette()[code]
        dbg_h, dbg_w = debug_bgr.shape[:2]

        # Crisp border around debug view
        cv2.rectangle(
            debug_bgr,
            (0, 0),
            (dbg_w - 1, dbg_h - 1),
            settings.COLOR_DEBUG_BORDER_BGR,
            1,
        )
        return debug_bgr
