"""Color-agnostic computer vision and Tesla AR overlay package.

Description:
    Exposes the full 6-stage vision stack: preprocessing with auto polarity and
    road-mat isolation, bottom-up horizontal strip lane tracking, segment-by-
    segment slope/curvature analysis, the orchestrated pipeline, and the
    Tesla-style AR HUD renderer.
"""

from src.vision.boundary_observer import RoadBoundaryObserver
from src.vision.ground_plane import GroundPlaneProjector
from src.vision.lane_filter import TemporalLaneFilter
from src.vision.lane_tracker import BottomUpLaneTracker, DashBlob, PureDashedLineTracker
from src.vision.models import (
    LaneSegment,
    LaneTrackingResult,
    PreprocessOutput,
    RoadBoundaryObservation,
    SlopeAnalysis,
    StripObservation,
    VisionResult,
)
from src.vision.pipeline import ColorAgnosticVisionPipeline
from src.vision.preprocessor import ColorAgnosticPreprocessor
from src.vision.renderer import TeslaOverlayRenderer
from src.vision.slope_analyzer import SlopeAnalyzer

__all__ = [
    "BottomUpLaneTracker",
    "ColorAgnosticPreprocessor",
    "ColorAgnosticVisionPipeline",
    "DashBlob",
    "GroundPlaneProjector",
    "LaneSegment",
    "LaneTrackingResult",
    "PreprocessOutput",
    "PureDashedLineTracker",
    "RoadBoundaryObservation",
    "RoadBoundaryObserver",
    "SlopeAnalysis",
    "SlopeAnalyzer",
    "StripObservation",
    "TemporalLaneFilter",
    "TeslaOverlayRenderer",
    "VisionResult",
]
