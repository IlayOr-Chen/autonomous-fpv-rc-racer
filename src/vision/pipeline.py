"""End-to-end color-agnostic computer vision pipeline orchestrator.

Description:
    Connects ``ColorAgnosticPreprocessor``, ``BottomUpLaneTracker``, and
    ``SlopeAnalyzer`` into a single stateful real-time pipeline producing
    ``VisionResult`` outputs and colorized CV debug masks.
"""

import time
from typing import Optional

import cv2
import numpy as np

from src.config import TunableProfile, settings
from src.vision.boundary_observer import RoadBoundaryObserver
from src.vision.lane_filter import TemporalLaneFilter
from src.vision.lane_tracker import BottomUpLaneTracker
from src.vision.models import PreprocessOutput, VisionResult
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
        self._tracker: BottomUpLaneTracker = BottomUpLaneTracker()
        self._lane_filter: TemporalLaneFilter = TemporalLaneFilter()
        self._is_live_rc_source: bool = False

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
        """Select lowered red ROI horizon automatically for upward-pitched Live RC camera vs simulator.

        input: is_live_rc (bool) True when connected to the physical RC car RTSP camera
        output: active vertical ROI top crop ratio float
        """
        self._is_live_rc_source = bool(is_live_rc)
        if self._is_live_rc_source:
            active_ratio = self._profile.real_car_roi_top_ratio
            self._preprocessor.set_roi_top_override(active_ratio)
        else:
            active_ratio = self._profile.roi_top_ratio
            self._preprocessor.set_roi_top_override(None)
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
        if self._is_live_rc_source and not roi_changed:
            self._preprocessor.set_roi_top_override(profile.real_car_roi_top_ratio)

    def reset(self) -> None:
        """Clear temporal tracking, lane filter, and polarity hysteresis state.

        input: none
        output: None
        """
        self._preprocessor.reset()
        self._tracker.reset()
        self._lane_filter.reset()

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
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame must be a non-empty NumPy image array.")

        t0 = time.perf_counter()
        height, width = frame_bgr.shape[:2]
        step_dt = float(dt) if dt is not None else settings.SIM_DT_SEC

        pre = self._preprocessor.process(frame_bgr, compute_edges=build_debug_mask)
        # 1. Detect solid outer road borders FIRST and build opaque-wall occlusion mask
        boundary = RoadBoundaryObserver.observe(
            pre=pre,
            frame_width=width,
            camera_center_offset_pct=self._profile.camera_center_offset_pct,
        )
        # 2. Extract and chain dashes strictly INSIDE the unblocked drivable corridor & Near-PID zone
        raw_tracking = self._tracker.track(
            pre=pre,
            frame_width=width,
            camera_center_offset_pct=self._profile.camera_center_offset_pct,
            drivable_corridor_mask=boundary.drivable_corridor_mask,
        )
        raw_slope = SlopeAnalyzer.analyze(
            tracking=raw_tracking,
            frame_width=width,
            frame_height=height,
            roi_y_start=pre.roi_y_start,
            camera_center_offset_pct=self._profile.camera_center_offset_pct,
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
        )

    @staticmethod
    def _build_debug_mask(
        pre: PreprocessOutput,
        drivable_corridor_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compose a color-coded BGR debug visualization including the wall-blocked crimson zone.

        input: pre (PreprocessOutput), drivable_corridor_mask (Optional[np.ndarray])
        output: colorized BGR debug image matching ROI dimensions
        """
        roi_h, roi_w = pre.marking_mask.shape[:2]
        debug_bgr = np.zeros((roi_h, roi_w, settings.BGR_CHANNEL_COUNT), dtype=np.uint8)

        # Dark blue tint for isolated active track mat region
        road_bool = pre.road_mask > 0
        debug_bgr[road_bool] = settings.COLOR_DEBUG_ROAD_BGR

        # Subtle teal for Sobel/Canny edges inside ROI
        edge_bool = (pre.edge_mask > 0) & road_bool
        debug_bgr[edge_bool] = settings.COLOR_DEBUG_EDGE_BGR

        # Shade occluded zone behind solid road borders in crimson so wall blocking is unmistakable
        if (
            drivable_corridor_mask is not None
            and drivable_corridor_mask.shape[:2] == (roi_h, roi_w)
        ):
            blocked_bool = drivable_corridor_mask == 0
            debug_bgr[blocked_bool] = settings.COLOR_DEBUG_BLOCKED_BGR

        # Bright cyan-white for final extracted lane markings
        mark_bool = pre.marking_mask > 0
        debug_bgr[mark_bool] = settings.COLOR_DEBUG_MARKING_BGR

        # Crisp border around debug view
        cv2.rectangle(
            debug_bgr,
            (0, 0),
            (roi_w - 1, roi_h - 1),
            settings.COLOR_DEBUG_BORDER_BGR,
            1,
        )
        return debug_bgr
