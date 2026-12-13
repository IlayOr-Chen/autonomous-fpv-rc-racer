"""Centralized configuration constants for the Autonomous FPV RC Racer.

Description:
    Defines every hardware parameter, UDP protocol byte offset, RTSP stream
    setting, computer-vision threshold, PID controller gain, simulation
    physics constant, race recorder schema, CLI benchmark constant, and GUI
    layout dimension. Centralizing all constants here enforces a strict
    zero-magic-numbers policy across the entire repository.
"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Tuple

# ==============================================================================
# 0. COMMON NUMERICAL & IMAGE CONSTANTS
# ==============================================================================
MS_PER_SECOND: float = 1000.0
PERCENT_SCALE: float = 100.0
BGR_CHANNEL_COUNT: int = 3
BINARY_MASK_MAX_VAL: int = 255
CONNECTED_COMPONENTS_CONNECTIVITY: int = 8
EPSILON_NORM: float = 1e-9
EPSILON_SAFE_DIV: float = 1e-6
EPSILON_MIN_LATENCY_MS: float = 0.1

# ==============================================================================
# 1. PROJECT FILESYSTEM PATHS
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
CONFIG_DIR: Path = PROJECT_ROOT / "config"
DEFAULT_PROFILE_PATH: Path = CONFIG_DIR / "default_profile.json"
RECORDINGS_DIR: Path = PROJECT_ROOT / "recordings"
TMP_DEBUG_DIR: Path = PROJECT_ROOT / "tmp_debug"
SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")

# ==============================================================================
# 2. HARDWARE & COMMUNICATION CONSTANTS (RC CAR RTSP + UDP PROTOCOL)
# ==============================================================================
DEFAULT_RTSP_URL: str = "rtsp://172.16.11.1/live/ch00_1"
DEFAULT_CAR_IP: str = "172.16.11.1"
DEFAULT_CAR_UDP_PORT: int = 23458

# 16-byte UDP control packet layout (derived from starter beginner_car_control.py)
UDP_PACKET_LENGTH: int = 16
UDP_BASE_PACKET: Tuple[int, ...] = (
    0xCA, 0x47, 0xD5, 0x00,
    0x00, 0x00, 0x00, 0x00,
    0x66, 0x80, 0x80, 0x80,
    0x00, 0x00, 0x80, 0x99,
)
UDP_STEERING_BYTE_INDEX: int = 9
UDP_THROTTLE_BYTE_INDEX: int = 10
UDP_AUX_BYTE_INDEX: int = 11
UDP_CHECKSUM_BYTE_INDEX: int = 14
UDP_BYTE_MIN: int = 0x00
UDP_BYTE_MAX: int = 0xFF

# Safe hardware actuator byte bounds (calibrated for real RC motor/servo deadzones)
STEERING_BYTE_CENTER: int = 0x80      # 128 = straight
STEERING_BYTE_MIN: int = 0x40         # 64  = safe max left
STEERING_BYTE_MAX: int = 0xC0         # 192 = safe max right
STEERING_HARDWARE_CENTER_DEADBAND_PCT: float = 3.0
STEERING_HARDWARE_DEADZONE_RAMP_PCT: float = 2.0
STEERING_HARDWARE_DEADZONE_JUMP: int = 2
DEFAULT_STEERING_TRIM: int = 0
MIN_STEERING_TRIM: int = -20
MAX_STEERING_TRIM: int = 20
DEFAULT_STEERING_MAX_RANGE: int = 64  # Default 0x80 +/- 64 -> 0x40..0xC0; tunable up to 127 (0x01..0xFF)
MIN_STEERING_MAX_RANGE: int = 32
MAX_STEERING_MAX_RANGE: int = 127
# Asymmetric two-stage "knee" hardware steering calibration (balanced defaults, field-tunable via track_setup.py)
DEFAULT_STEERING_NORMAL_LEFT: int = 64
DEFAULT_STEERING_NORMAL_RIGHT: int = 64
DEFAULT_STEERING_MAX_LEFT: int = 127
DEFAULT_STEERING_MAX_RIGHT: int = 115
DEFAULT_STEERING_KNEE_THRESHOLD: float = 0.90
MIN_STEERING_KNEE_THRESHOLD: float = 0.50
MAX_STEERING_KNEE_THRESHOLD: float = 0.99
DEFAULT_INVERT_STEERING: bool = False
# Field-calibrated profile defaults (saved by scripts/track_setup.py on physical mini-RC car)
DEFAULT_PROFILE_ROI_TOP_RATIO: float = 0.583
DEFAULT_PROFILE_STEERING_TRIM: int = -8
DEFAULT_PROFILE_STEERING_MAX_RANGE: int = 95
DEFAULT_PROFILE_THROTTLE_MIN_FWD: int = 0x85   # 133 = measured forward motor breakaway floor
DEFAULT_PROFILE_THROTTLE_MIN_REV: int = 0x7B   # 123 = measured reverse motor breakaway floor
THROTTLE_BYTE_STOP: int = 0x80        # 128 = stop (<0.25 s fast neutral braking)
THROTTLE_BYTE_MIN_FWD: int = 0x8E     # 142 (0x80 + 14) = calibrated forward motor floor preventing corner stall
THROTTLE_BYTE_MAX_FWD: int = 0xA6     # 166 (0x80 + 38) = traction-safe indoor forward ceiling preventing spinout
THROTTLE_BYTE_MIN_REV: int = 0x75     # 117 = overcome real RC motor stall threshold (reverse)
THROTTLE_BYTE_MAX_REV: int = 0x5C     # 92  = crisp safe indoor max reverse speed (-36)
THROTTLE_FLOOR_FWD_MIN_BYTE: int = 0x81
THROTTLE_FLOOR_FWD_MAX_BYTE: int = 0x9C
THROTTLE_CEIL_FWD_MIN_BYTE: int = 0x8A
THROTTLE_CEIL_FWD_MAX_BYTE: int = 0xC0
THROTTLE_FLOOR_REV_MIN_BYTE: int = 0x62
THROTTLE_FLOOR_REV_MAX_BYTE: int = 0x7F

# Heartbeat & safety shutdown timing
HEARTBEAT_FREQUENCY_HZ: float = 20.0
HEARTBEAT_INTERVAL_SEC: float = 1.0 / HEARTBEAT_FREQUENCY_HZ  # 0.05 s
SAFETY_STOP_PACKET_COUNT: int = 10
SAFETY_STOP_INTERVAL_SEC: float = 0.02
UDP_SOCKET_TIMEOUT_SEC: float = 0.25

# Threaded latest-frame grabber settings (proven 15ms-age UDP-first RTSP with TCP fallback)
RTSP_TRANSPORT_AUTO: str = "auto"
RTSP_TRANSPORT_TCP: str = "tcp"
RTSP_TRANSPORT_UDP: str = "udp"
RTSP_DEFAULT_TRANSPORT: str = RTSP_TRANSPORT_UDP
RTSP_FFMPEG_AUTO_OPTIONS: str = "fflags;nobuffer|flags;low_delay|max_delay;0"
RTSP_FFMPEG_TCP_OPTIONS: str = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"
RTSP_FFMPEG_UDP_OPTIONS: str = "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0"
RTSP_MAX_DRAIN_GRABS: int = 2
MAX_FRESH_FRAME_AGE_MS: float = 350.0
ISOLATED_STREAM_QUEUE_MAXSIZE: int = 1
ISOLATED_STREAM_POLL_TIMEOUT_SEC: float = 0.005
ISOLATED_STREAM_TERMINATE_TIMEOUT_SEC: float = 1.0
DRIVING_ENGINE_LOOP_INTERVAL_SEC: float = 0.012
DRIVING_ENGINE_IDLE_SLEEP_SEC: float = 0.003
LIVE_LATENCY_EMA_ALPHA: float = 0.25
FRAME_GRABBER_POLL_SLEEP_SEC: float = 0.002
FRAME_GRABBER_RECONNECT_DELAY_SEC: float = 0.5
FRAME_GRABBER_OPEN_TIMEOUT_SEC: float = 3.0
FRAME_GRABBER_READ_TIMEOUT_SEC: float = 2.0
FRAME_GRABBER_MAX_CONSECUTIVE_FAILS: int = 15
LIVE_STREAM_WATCHDOG_TIMEOUT_SEC: float = 1.0
CAPTURE_BUFFER_SIZE: int = 1
THREAD_JOIN_TIMEOUT_SEC: float = 1.5
SPEED_PERCENT_MIN_REVERSE: float = -100.0
DEFAULT_VIDEO_FPS: float = 30.0
DEFAULT_FRAME_WIDTH: int = 640
DEFAULT_FRAME_HEIGHT: int = 480

# ==============================================================================
# 3. COLOR-AGNOSTIC COMPUTER VISION CONSTANTS
# ==============================================================================
# Polarity modes
POLARITY_AUTO: str = "AUTO"
POLARITY_DARK_ON_LIGHT: str = "DARK_LINES_ON_LIGHT_ROAD"
POLARITY_LIGHT_ON_DARK: str = "LIGHT_LINES_ON_DARK_ROAD"
VALID_POLARITY_MODES: Tuple[str, ...] = (
    POLARITY_AUTO,
    POLARITY_DARK_ON_LIGHT,
    POLARITY_LIGHT_ON_DARK,
)

# Horizon ROI crop & fast internal working resolution
VISION_WORKING_WIDTH_PX: int = 640
VISION_REF_WIDTH_PX: float = 320.0
VISION_MIN_WORKING_HEIGHT_PX: int = 48
DEFAULT_ROI_TOP_RATIO: float = 0.55   # Simulator & standard FPV horizon (keeps bottom 45%)
DEFAULT_REAL_CAR_ROI_TOP_RATIO: float = 0.61  # Lowered red horizon for upward-pitched Live RC camera (excludes stairs, backpacks & upper #2)
MIN_ROI_TOP_RATIO: float = 0.25
MAX_ROI_TOP_RATIO: float = 0.75
ROI_BOTTOM_MARGIN_RATIO: float = 0.99
FAR_FIELD_IGNORE_TOP_RATIO: float = 0.04  # Safely below horizon while unlocking far preview dashes
FAR_ZONE_Y_END_RATIO: float = 0.42        # Top 42% of ROI: Far Preview Zone
MID_ZONE_Y_END_RATIO: float = 0.70        # 42%-70% of ROI: Mid Curve Zone
NEAR_ZONE_Y_START_RATIO: float = 0.70     # Bottom 30% of ROI: Near Alignment Zone
DEFAULT_CAMERA_CENTER_OFFSET_PCT: float = 0.0
MIN_CAMERA_CENTER_OFFSET_PCT: float = -15.0
MAX_CAMERA_CENTER_OFFSET_PCT: float = 15.0

# Illumination normalization & adaptive contrast
GAUSSIAN_BLUR_KERNEL_SIZE: int = 5
WORKING_GAUSSIAN_BLUR_KERNEL_SIZE: int = 3
CLAHE_CLIP_LIMIT: float = 2.5
CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)
DEFAULT_ADAPTIVE_BLOCK_SIZE: int = 31
MIN_ADAPTIVE_BLOCK_SIZE: int = 11
MAX_ADAPTIVE_BLOCK_SIZE: int = 71
MIN_WORKING_ADAPTIVE_BLOCK_SIZE: int = 9
DEFAULT_ADAPTIVE_C_OFFSET: float = 12.0
MIN_ADAPTIVE_C_OFFSET: float = 2.0
MAX_ADAPTIVE_C_OFFSET: float = 30.0
MIN_RELATIVE_CONTRAST: float = 24.0
# Color-agnostic HSV saturation deviation & warm-floor exclusion (detects colored markers without wood/beige floor)
SATURATION_BAND_COUNT: int = 6
SATURATION_DEVIATION_THRESHOLD: float = 90.0
SATURATION_CONTRAST_GATE_MIN: float = 8.0
WARM_FLOOR_HUE_MIN: int = 8
WARM_FLOOR_HUE_MAX: int = 55
# Row-band percentile V-channel luminance contrast (clean 640px color-agnostic marking extraction)
CONTRAST_BAND_COUNT: int = 6
CONTRAST_LIGHT_ROAD_PERCENTILE: float = 75.0
CONTRAST_DARK_ROAD_PERCENTILE: float = 25.0
CONTRAST_OFFSET_GAIN: float = 1.85
CONTRAST_MIN_THRESHOLD: float = 22.0
# Polarity-aware mat surface validator flanking candidate lane center
MAT_VALIDATOR_FLANK_RATIO: float = 0.15
MAT_VALIDATOR_MIN_NEUTRAL_FRACTION: float = 0.50
MAT_VALIDATOR_LIGHT_V_RATIO: float = 0.70
MAT_VALIDATOR_LIGHT_P90_PERCENTILE: float = 90.0
MAT_VALIDATOR_WARM_HUE_MIN: int = 5
MAT_VALIDATOR_WARM_HUE_MAX: int = 55
MAT_VALIDATOR_WARM_SAT_MIN: int = 6
MAT_VALIDATOR_DARK_V_MAX: float = 145.0
MAT_VALIDATOR_DARK_SAT_MAX: float = 95.0
MAT_VALIDATOR_MIN_SAMPLES: int = 6
# Dynamic lane width adaptation (EMA updated whenever borders/dashes are visible)
DYNAMIC_LANE_WIDTH_EMA_ALPHA: float = 0.15
DYNAMIC_LANE_WIDTH_MIN_SCALE: float = 0.45
DYNAMIC_LANE_WIDTH_MAX_SCALE: float = 2.20
DYNAMIC_LANE_WIDTH_RATIO_MIN: float = 0.14
DYNAMIC_LANE_WIDTH_RATIO_MAX: float = 0.90
# Collinear broken-border bridging before wall occlusion mask
BOUNDARY_GAP_BRIDGE_KERNEL_SIZE: int = 7
BOUNDARY_COLLINEAR_MAX_GAP_RATIO: float = 0.14
BOUNDARY_COLLINEAR_MAX_ANGLE_DIFF_DEG: float = 24.0
BOUNDARY_COLLINEAR_LINK_THICKNESS_PX: int = 3

# Polarity sampling patch (relative to ROI dimensions, centered near bottom)
ROAD_PATCH_Y_START_RATIO: float = 0.68
ROAD_PATCH_Y_END_RATIO: float = 0.96
ROAD_PATCH_X_START_RATIO: float = 0.25
ROAD_PATCH_X_END_RATIO: float = 0.75
POLARITY_BRIGHTNESS_THRESHOLD: float = 128.0
POLARITY_HYSTERESIS_MARGIN: float = 12.0
POLARITY_DARK_ASPHALT_MAX_LUMA: float = 86.0
POLARITY_LIGHT_MAT_MIN_LUMA: float = 148.0
POLARITY_TAIL_LOW_PERCENTILE: float = 1.0
POLARITY_TAIL_HIGH_PERCENTILE: float = 99.0
POLARITY_TAIL_DOMINANCE_MARGIN: float = 6.0
POLARITY_BARE_FLOOR_BRIGHT_MIN_TAIL: float = 28.0
BORDER_HORIZ_OPEN_W: int = 19
BORDER_HORIZ_OPEN_H: int = 1
BORDER_HORIZ_CLOSE_W: int = 5
BORDER_HORIZ_CLOSE_H: int = 1
BORDER_HORIZ_MAX_Y_RATIO: float = 0.68

# Gradient magnitude (Sobel / Canny) & morphological road isolation
SOBEL_KERNEL_SIZE: int = 3
SOBEL_MAGNITUDE_THRESHOLD: int = 32
CANNY_LOW_THRESHOLD: int = 45
CANNY_HIGH_THRESHOLD: int = 135
MORPH_OPEN_KERNEL_SIZE: int = 3
MORPH_CLOSE_KERNEL_SIZE: int = 3
ROAD_SURFACE_BASE_TOLERANCE: float = 34.0
ROAD_SURFACE_MAD_MULTIPLIER: float = 2.4
ROAD_SURFACE_MAX_TOLERANCE: float = 52.0
ROAD_MASK_DOWNSCALE: float = 0.5
ROAD_MASK_MIN_DOWNSCALE_W: int = 32
ROAD_MASK_MIN_DOWNSCALE_H: int = 16
ROAD_CLOSE_KERNEL_W: int = 11
ROAD_CLOSE_KERNEL_H: int = 7
ROAD_ERODE_KERNEL_SIZE: int = 5
ROAD_ANCHOR_Y_START_RATIO: float = 0.80
ROAD_ANCHOR_X_START_RATIO: float = 0.20
ROAD_ANCHOR_X_END_RATIO: float = 0.80
MIN_ROAD_MASK_AREA_RATIO: float = 0.10

# Bottom-up sliding-window / strip lane tracker (strict near-to-mid field focus)
NUM_TRACKING_STRIPS: int = 10
BOTTOM_ZONE_STRIP_COUNT: int = 3
WIDTH_LEARNING_STRIP_LIMIT: int = 4
MIN_RUN_WIDTH_PX: int = 2
MAX_RUN_WIDTH_RATIO: float = 0.22
STRIP_ACTIVE_ROW_FRACTION: float = 0.25
PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO: float = 0.34
PERSPECTIVE_TOP_HALF_WIDTH_RATIO: float = 0.16
PERSPECTIVE_WIDTH_DECAY_MIN: float = 0.35
PERSPECTIVE_WIDTH_DECAY_SLOPE: float = 0.50
CENTER_SEARCH_TOLERANCE_RATIO: float = 0.12
BORDER_SEARCH_TOLERANCE_RATIO: float = 0.16
BOTTOM_ZONE_TOLERANCE_BOOST: float = 1.25
TRIPLET_MIN_RUNS: int = 3
TRIPLET_SYMMETRY_TOLERANCE: float = 0.30
TRIPLET_MIN_WIDTH_FACTOR: float = 0.55
TRIPLET_MAX_WIDTH_FACTOR: float = 1.65
TRIPLET_MID_TOLERANCE_MULTIPLIER: float = 1.40
TRIPLET_MID_SCORE_WEIGHT: float = 0.60
BORDER_MIN_OFFSET_FROM_DASH_RATIO: float = 0.30
RUN_ROLE_DASH: str = "DASH"
RUN_ROLE_SOLID_LEFT: str = "SOLID_LEFT_BORDER"
RUN_ROLE_SOLID_RIGHT: str = "SOLID_RIGHT_BORDER"
RUN_ROLE_SOLID_UNKNOWN: str = "SOLID_BORDER"
SOLID_COMPONENT_MIN_HEIGHT_RATIO: float = 0.44
DASH_COMPONENT_MAX_HEIGHT_RATIO: float = 0.40
ROAD_FLANK_PROBE_INNER_RATIO: float = 0.02
ROAD_FLANK_PROBE_OUTER_RATIO: float = 0.24
ROAD_FLANK_BOTH_MIN_RATIO: float = 0.58
ROAD_FLANK_ASYMMETRY_THRESHOLD: float = 0.14
DASH_PRIORITY_SEARCH_MULTIPLIER: float = 2.10
STRIP_CONF_TWO_BORDERS: float = 0.90
STRIP_CONF_DASH_AND_BORDER: float = 0.86
STRIP_CONF_DASH_ONLY: float = 0.74
STRIP_CONF_SINGLE_BORDER: float = 0.58
CONFIDENCE_COVERAGE_WEIGHT: float = 0.55
CONFIDENCE_STRIP_WEIGHT: float = 0.45
NEAR_STRIP_FIT_WEIGHT_BOOST: float = 1.40
FIT_OUTLIER_RESIDUAL_RATIO: float = 0.08
MIN_LANE_WIDTH_RATIO: float = 0.16
MAX_LANE_WIDTH_RATIO: float = 0.92
MIN_RECONSTRUCTED_HALF_WIDTH_PX: float = 12.0
MAX_STRIP_STEP_SHIFT_RATIO: float = 0.12
MAX_STEP_JUMP_MULTIPLIER: float = 1.45
RUNNING_DX_SMOOTHING_ALPHA: float = 0.40
CENTER_FUSION_WEIGHT: float = 0.62
SINGLE_BORDER_CENTER_WEIGHT: float = 0.75
LANE_SMOOTHING_ALPHA: float = 0.40
TURN_MEMORY_DECAY: float = 0.92
TURN_MEMORY_BASE_CONFIDENCE: float = 0.35
MAX_BORDER_PROXIMITY_METRIC: float = 1.5
LANE_SIDE_DEADBAND: float = 0.05
MAX_BLIND_FRAMES_MEMORY: int = 16
POLYFIT_DEGREE: int = 2
MIN_POINTS_FOR_QUADRATIC: int = 4

# Pure Dashed-Center-Line Blob Filter & Bottom-Up Chaining (calibrated from Phase 0 forensics)
DASH_MIN_WIDTH_PX: int = 2
DASH_MIN_HEIGHT_PX: int = 2
DASH_MIN_AREA_PX: int = 8
DASH_FAR_MIN_AREA_PX: int = 4
DASH_FAR_MIN_WIDTH_PX: int = 2
DASH_FAR_MIN_HEIGHT_PX: int = 2
DASH_MAX_WIDTH_RATIO: float = 0.24
DASH_MAX_HEIGHT_RATIO: float = 0.48
DASH_MAX_AREA_RATIO: float = 0.032
DASH_MAX_PERIMETER_RATIO: float = 0.42
DASH_MAX_ASPECT_RATIO: float = 8.5
DASH_MIN_PEAK_CONTRAST: float = 32.0
DASH_MIN_SOLIDITY: float = 0.56
DASH_MIN_FILL_RATIO: float = 0.22
DASH_SOLIDITY_MIN_AREA_FACTOR: int = 2
DASH_ROAD_BRIDGE_MIN_RATIO: float = 0.72
DASH_ROAD_BRIDGE_SAMPLES: int = 9
DASH_BRIDGE_T_MIN: float = 0.12
DASH_BRIDGE_T_MAX: float = 0.88
DASH_MAX_DX_STEP_RATIO: float = 0.20
DASH_MIN_VERTICAL_ANGLE_DEG: float = 10.0
DASH_PRIOR_SPATIAL_PENALTY_WEIGHT: float = 0.45
DASH_BORDER_RECON_MIN_Y_RATIO: float = 0.50
DASH_BORDER_RECON_CONFIDENCE: float = 0.72
DASH_PERIODICITY_MIN_GAP_M: float = 0.06
DASH_PERIODICITY_MAX_GAP_M: float = 2.40
DASH_PERIODICITY_MAX_RATIO: float = 3.2

# Secondary solid road boundary observer & opaque wall occlusion mask
BOUNDARY_SIDE_LEFT: str = "LEFT"
BOUNDARY_SIDE_RIGHT: str = "RIGHT"
BOUNDARY_SIDE_UNKNOWN: str = "UNKNOWN"
BOUNDARY_MIN_AREA_PX: int = 24
BOUNDARY_HORIZ_WALL_MIN_WIDTH_RATIO: float = 0.22
BOUNDARY_HORIZ_WALL_MIN_ASPECT: float = 5.5
BOUNDARY_HORIZ_WALL_MIN_AREA_PX: int = 18
BOUNDARY_FLANK_PROBE_RATIO: float = 0.14
BOUNDARY_FLANK_ASYMMETRY_MIN: float = 0.08
BOUNDARY_CENTER_DASH_MAX_W_RATIO: float = 0.22
BOUNDARY_CENTER_DASH_MAX_H_RATIO: float = 0.55
BOUNDARY_CENTER_DASH_MIN_FLANK_ROAD: float = 0.75
BOUNDARY_MAX_GUARDRAIL_POINTS: int = 16
BOUNDARY_DEFAULT_MARGIN: float = 1.0
WALL_OCCLUSION_DILATE_KERNEL_SIZE: int = 3
WALL_FLOOD_CONNECTIVITY: int = 4
WALL_BUMPER_ANCHOR_Y_RATIO: float = 0.12
WALL_BUMPER_ANCHOR_X_HALF_RATIO: float = 0.18
FRONT_WALL_CONE_X_MIN_RATIO: float = 0.35
FRONT_WALL_CONE_X_MAX_RATIO: float = 0.65
FRONT_WALL_DIST_PERCENTILE: float = 25.0
NEAR_PID_ZONE_RATIO: float = 0.54
COLOR_BOUNDARY_GUARDRAIL_BGR: Tuple[int, int, int] = (35, 110, 255)
COLOR_DEBUG_BLOCKED_BGR: Tuple[int, int, int] = (25, 20, 125)
BOUNDARY_GUARDRAIL_THICKNESS: int = 3

# Ground-plane perspective homography (camera ROI ratios -> flat 2D ground meters)
HOMOGRAPHY_SRC_TOP_LEFT_RATIO: Tuple[float, float] = (0.28, 0.04)
HOMOGRAPHY_SRC_TOP_RIGHT_RATIO: Tuple[float, float] = (0.72, 0.04)
HOMOGRAPHY_SRC_BOTTOM_LEFT_RATIO: Tuple[float, float] = (0.04, 0.96)
HOMOGRAPHY_SRC_BOTTOM_RIGHT_RATIO: Tuple[float, float] = (0.96, 0.96)
HOMOGRAPHY_DST_FAR_Z_M: float = 2.60
HOMOGRAPHY_DST_NEAR_Z_M: float = 0.42
HOMOGRAPHY_DST_HALF_WIDTH_M: float = 0.72
DASH_FLANK_PROBE_INNER_RATIO: float = 0.02
DASH_FLANK_PROBE_OUTER_RATIO: float = 0.15
DASH_FLANK_MIN_ROAD_RATIO: float = 0.65
DASH_FLANK_MAX_ASYMMETRY: float = 0.26
DASH_EDGE_EXEMPT_MIN_ROAD_RATIO: float = 0.78
DASH_EDGE_EXEMPT_MAX_HEIGHT_RATIO: float = 0.26
DASH_EDGE_EXEMPT_MAX_WIDTH_RATIO: float = 0.16
DASH_EDGE_MARGIN_PX: int = 3
DASH_ANCHOR_MAX_Y_PENALTY: float = 0.90
DASH_ANCHOR_TEMPORAL_WEIGHT: float = 1.20
DASH_ANCHOR_TEMPORAL_MAX_JUMP_RATIO: float = 0.35
DASH_ANCHOR_CHAIN_BONUS_PX: float = 45.0
DASH_CHAIN_MIN_DY_PX: float = 3.0
DASH_CHAIN_BOTTOM_MAX_STEP_RATIO: float = 0.50
DASH_CHAIN_TOP_MAX_STEP_RATIO: float = 0.34
DASH_CHAIN_FIRST_MAX_ANGLE_DEG: float = 38.0
DASH_CHAIN_CURVE_FIRST_MAX_ANGLE_DEG: float = 68.0
DASH_CHAIN_MAX_TURN_DELTA_DEG: float = 35.0
DASH_CHAIN_MAX_AREA_GROWTH: float = 3.5
DASH_CHAIN_BOTTOM_CLIP_MARGIN_PX: float = 12.0
DASH_CHAIN_PREV_SLOPE_PRIOR_WEIGHT: float = 0.85
DASH_CHAIN_SIZE_PENALTY_WEIGHT: float = 0.18
DASH_CHAIN_ANGLE_COST_WEIGHT: float = 0.35
DASH_CONF_PER_BLOB_WEIGHT: float = 0.22
DASH_CONF_MIN_SINGLE: float = 0.55
DASH_CONF_BASE_MULTI: float = 0.58
DASH_PRIMARY_NEAR_COUNT: int = 3
DASH_SINGLE_SYNTH_DY_RATIO: float = 0.25
DASH_BORDER_PROXIMITY_NORM_RATIO: float = 0.45
CAMERA_CENTER_FRACTION_MIN: float = 0.10
CAMERA_CENTER_FRACTION_MAX: float = 0.90
COLOR_NEAR_DASH_MARKING_BGR: Tuple[int, int, int] = (0, 255, 255)
NEAR_DASH_MARKER_RADIUS_PX: int = 8

# Segment-by-segment dashed-line slope & near-dominant curvature estimation
MIN_POINTS_FOR_SLOPE: int = 2
MIN_DASH_POINTS_FOR_SLOPE: int = 2
NEAR_SLOPE_MAX_SEGMENTS: int = 3
NEAR_SLOPE_DECAY_WEIGHT: float = 0.65
ANCHOR_LATERAL_PRIMARY_WEIGHT: float = 0.75
ANCHOR_LATERAL_SECOND_WEIGHT: float = 0.25
DASH_SLOPE_BLEND_WEIGHT: float = 0.75
DASH_UPPER_SPAN_THRESHOLD: float = 0.55
GROUND_HORIZON_RATIO: float = 0.48
GROUND_HORIZON_MIN_GAP_PX: float = 12.0
GROUND_MIN_HORIZON_DELTA_PX: float = 12.0
GROUND_MIN_DZ_M: float = 0.05
GROUND_HEADING_CURVATURE_NORMALIZER: float = 1.05
LOOKAHEAD_POINT_FRACTION: float = 0.42
NEAR_ANCHOR_POINT_FRACTION: float = 0.22
MID_LOOKAHEAD_POINT_FRACTION: float = 0.65
NEAR_FIELD_ERROR_WEIGHT: float = 0.70
MID_FIELD_ERROR_WEIGHT: float = 0.30
NEAR_SLOPE_SPLIT_FRACTION: float = 0.50
CURVATURE_SLOPE_WEIGHT: float = 0.65
CURVATURE_DELTA_WEIGHT: float = 0.35
MAX_CURVATURE_NORMALIZER: float = 1.35
HIGH_CURVATURE_THRESHOLD: float = 0.45
BEND_DIVERGENCE_WEIGHT: float = 0.60
BEND_SLOPE_CHANGE_WEIGHT: float = 0.40
BEND_SLOPE_NORMALIZER_RAD: float = 1.10

# Temporal lane filtering, outlier gating & dt-aware confidence decay
LANE_FILTER_LATERAL_TAU_SEC: float = 0.035
LANE_FILTER_SLOPE_TAU_SEC: float = 0.055
LANE_FILTER_VELOCITY_ALPHA: float = 0.25
LANE_FILTER_MAX_VELOCITY: float = 2.5
OUTLIER_LATERAL_JUMP_GATE: float = 0.26
OUTLIER_SLOPE_JUMP_GATE_RAD: float = 0.65
OUTLIER_RELOCK_CONSECUTIVE_FRAMES: int = 3
FILTER_REJECT_VELOCITY_DECAY: float = 0.50
CONFIDENCE_BOTH_ZONES_BASE: float = 0.92
CONFIDENCE_SINGLE_ZONE_BASE: float = 0.70
CONFIDENCE_DECAY_TAU_SEC: float = 0.35
BLIND_VELOCITY_HOLD_MAX_SEC: float = 0.15

# Tesla-style AR overlay colors & HUD geometry (OpenCV BGR format)
OVERLAY_OUTLINE_BGR: Tuple[int, int, int] = (15, 18, 24)
COLOR_YELLOW_CENTER_BGR: Tuple[int, int, int] = (0, 235, 255)
COLOR_CYAN_CARPET_BGR: Tuple[int, int, int] = (255, 210, 40)
COLOR_LEFT_BORDER_BGR: Tuple[int, int, int] = (255, 160, 40)
COLOR_RIGHT_BORDER_BGR: Tuple[int, int, int] = (255, 160, 40)
COLOR_DASHED_MARKING_BGR: Tuple[int, int, int] = (40, 255, 160)
COLOR_SLOPE_VECTOR_BGR: Tuple[int, int, int] = (80, 255, 140)
COLOR_FAR_SLOPE_VECTOR_BGR: Tuple[int, int, int] = (0, 175, 255)
COLOR_PHASE_STRAIGHT_BGR: Tuple[int, int, int] = (90, 255, 130)
COLOR_PHASE_BRAKE_BGR: Tuple[int, int, int] = (60, 155, 255)
COLOR_PHASE_APEX_BGR: Tuple[int, int, int] = (255, 225, 70)
COLOR_PHASE_RECOVERY_BGR: Tuple[int, int, int] = (75, 80, 255)
COLOR_PHASE_APPROACH_BGR: Tuple[int, int, int] = (40, 180, 255)
COLOR_PHASE_TURNING_BGR: Tuple[int, int, int] = (255, 200, 50)
COLOR_NEAR_ZONE_LINE_BGR: Tuple[int, int, int] = (90, 230, 120)
COLOR_FAR_ZONE_LINE_BGR: Tuple[int, int, int] = (255, 195, 50)
COLOR_NEAR_TARGET_BGR: Tuple[int, int, int] = (70, 255, 130)
COLOR_FAR_TARGET_BGR: Tuple[int, int, int] = (255, 165, 30)
COLOR_CHECKPOINT_OUTER_BGR: Tuple[int, int, int] = (230, 255, 60)
COLOR_CHECKPOINT_INNER_BGR: Tuple[int, int, int] = (90, 255, 160)
COLOR_REJECTED_BORDER_BGR: Tuple[int, int, int] = (115, 115, 125)
CHECKPOINT_RING_MIN_RADIUS_PX: int = 6
CHECKPOINT_RING_MAX_RADIUS_PX: int = 16
CHECKPOINT_GLOW_EXTRA_RADIUS_PX: int = 4
CHECKPOINT_INNER_DOT_RADIUS_PX: int = 3
CHECKPOINT_GLOW_ALPHA: float = 0.35
CHECKPOINT_INDEX_FONT_SCALE: float = 0.38
COLOR_TARGET_RETICLE_BGR: Tuple[int, int, int] = (60, 220, 255)
COLOR_HORIZON_LINE_BGR: Tuple[int, int, int] = (120, 120, 255)
COLOR_HUD_TEXT_BGR: Tuple[int, int, int] = (245, 248, 255)
COLOR_HUD_BG_BGR: Tuple[int, int, int] = (18, 22, 30)
COLOR_DEBUG_ROAD_BGR: Tuple[int, int, int] = (55, 32, 18)
COLOR_DEBUG_EDGE_BGR: Tuple[int, int, int] = (110, 110, 30)
COLOR_DEBUG_MARKING_BGR: Tuple[int, int, int] = (255, 245, 90)
COLOR_DEBUG_BORDER_BGR: Tuple[int, int, int] = (180, 210, 255)
DEBUG_MASK_PALETTE_SIZE: int = 16
DEBUG_MASK_BIT_ROAD: int = 1
DEBUG_MASK_BIT_EDGE: int = 2
DEBUG_MASK_BIT_BLOCKED: int = 4
DEBUG_MASK_BIT_MARKING: int = 8
VISION_CONTRAST_SAMPLE_STRIDE: int = 4
VISION_DEBUG_STRIDE: int = 2
CARPET_ALPHA_BLEND: float = 0.24
OVERLAY_LINE_THICKNESS: int = 3
CENTER_LINE_THICKNESS: int = 4
CENTER_OUTLINE_EXTRA_PX: int = 4
HORIZON_DASH_LENGTH_PX: int = 14
HORIZON_GAP_LENGTH_PX: int = 10
HORIZON_LABEL_X_PX: int = 10
HORIZON_LABEL_MIN_Y_PX: int = 16
HORIZON_LABEL_Y_OFFSET_PX: int = 6
HORIZON_FONT_SCALE: float = 0.42
DASH_MARKER_OUTER_RADIUS_PX: int = 6
DASH_MARKER_INNER_RADIUS_PX: int = 4
DASH_MARKER_DIAMOND_HALF_PX: int = 6
SLOPE_ARROW_DIVISOR: int = 4
SLOPE_ARROW_TIP_LENGTH: float = 0.35
RETICLE_BASE_RADIUS_PX: int = 12
RETICLE_PULSE_AMPLITUDE_PX: float = 3.0
RETICLE_PULSE_SPEED_RAD: float = 0.25
RETICLE_INNER_RADIUS_PX: int = 4
RETICLE_CROSSHAIR_LEN_PX: int = 5
HUD_PIP_WIDTH_RATIO: float = 0.28
HUD_PIP_MARGIN_PX: int = 12
HUD_PIP_MIN_WIDTH_PX: int = 120
HUD_PIP_MIN_HEIGHT_PX: int = 48
HUD_PIP_LABEL_OFFSET_X_PX: int = 6
HUD_PIP_LABEL_OFFSET_Y_PX: int = 15
HUD_PIP_FONT_SCALE: float = 0.42
HUD_PANEL_X_PX: int = 12
HUD_PANEL_Y_PX: int = 12
HUD_PANEL_WIDTH_PX: int = 470
HUD_PANEL_HEIGHT_PX: int = 206
HUD_PANEL_ALPHA: float = 0.72
HUD_TEXT_OFFSET_X_PX: int = 10
HUD_TEXT_START_Y_PX: int = 22
HUD_TEXT_LINE_STEP_PX: int = 21
HUD_PRIMARY_FONT_SCALE: float = 0.48
HUD_SECONDARY_FONT_SCALE: float = 0.43
ZONE_TARGET_RADIUS_PX: int = 7
ZONE_DIVIDER_DASH_LEN_PX: int = 10
ZONE_DIVIDER_GAP_LEN_PX: int = 8

# ==============================================================================
# 4. AUTONOMOUS CONTROL LOOP CONSTANTS (WHEEL 0-100%, SPEED 0-100%)
# ==============================================================================
WHEEL_PERCENT_MIN: float = 0.0
WHEEL_PERCENT_CENTER: float = 50.0
WHEEL_PERCENT_MAX: float = 100.0
SPEED_PERCENT_MIN: float = 0.0
SPEED_PERCENT_MAX: float = 100.0

# PID + curvature feedforward steering defaults
DEFAULT_PID_KP: float = 58.0
DEFAULT_PID_KI: float = 0.2
DEFAULT_PID_KD: float = 3.5
DEFAULT_CURVATURE_FF_GAIN: float = 8.0
PID_INTEGRAL_CLAMP: float = 25.0
PID_DERIVATIVE_FILTER_ALPHA: float = 0.35
PID_DERIVATIVE_TAU_SEC: float = 0.06
DERIVATIVE_RESET_DROPOUT_SEC: float = 0.20
PID_MIN_DT_SEC: float = 1e-4
PID_MAX_DT_SEC: float = 0.25

# Near-Slope Dominant Hybrid Steering + Anti-Drift Deadband + Turn Commitment
NEAR_SLOPE_STEER_GAIN: float = 13.5
FAR_SLOPE_STEER_GAIN: float = 2.0
LATERAL_ERROR_STEER_GAIN: float = 140.0
FAR_PREVIEW_LOW_SPEED_WEIGHT: float = 0.08
FAR_PREVIEW_HIGH_SPEED_WEIGHT: float = 0.24
FAR_PREVIEW_FEEDFORWARD_GAIN: float = 16.0
STEERING_DEADZONE_RAMP_PCT: float = 6.0
SLOPE_EMA_ALPHA: float = 0.45
STRAIGHT_LATERAL_DEADBAND: float = 0.03
STRAIGHT_SLOPE_DEADBAND_RAD: float = 0.05236  # 3.0 degrees anti-drift deadband
STRAIGHT_LOCK_MAX_SLOPE_RAD: float = 0.12
STRAIGHT_LOCK_MAX_LAT_ERR: float = 0.14
STRAIGHT_LOCK_EMA_ALPHA: float = 0.28
STRAIGHT_OUTLIER_CONFIRM_FRAMES: int = 2
ADAPTIVE_PP_CURVATURE_SCALE: float = 0.65
ADAPTIVE_PP_MIN_BLEND: float = 0.0
ADAPTIVE_PP_MAX_BLEND: float = 0.14
FULL_LOCK_SHARP_SLOPE_RAD: float = 0.92
NONLINEAR_CORNER_KNEE: float = 0.42
NONLINEAR_CORNER_BOOST_EXP: float = 0.68
STEERING_NEAR_DOMINANCE_BLEND: float = 0.90
STEERING_HYBRID_PP_BLEND: float = 0.10

# 3-Tier Autonomous Control Architecture (DASHED_TRACK / BOUNDARY_GUIDED_TURN / REVERSE_COUNTER_STEER)
CONTROL_TIER_DASHED_TRACK: str = "DASHED_TRACK"
CONTROL_TIER_BOUNDARY_TURN: str = "BOUNDARY_GUIDED_TURN"
CONTROL_TIER_REVERSE_COUNTER: str = "REVERSE_COUNTER_STEER"
BOUNDARY_TURN_BASE_STEER_OFFSET_PCT: float = 36.0
BOUNDARY_TURN_WALL_REPULSION_GAIN_PCT: float = 48.0
BOUNDARY_TURN_TIGHT_MARGIN_NORM: float = 0.45
BOUNDARY_TURN_FULL_LOCK_MARGIN: float = 0.26
BOUNDARY_TURN_SPEED_FACTOR: float = 0.88
FRONT_WALL_SLOWDOWN_DIST_NORM: float = 0.58
FRONT_WALL_TURN_DIST_NORM: float = 0.52
FRONT_WALL_FULL_LOCK_DIST_NORM: float = 0.34
WALL_OPEN_BIAS_THRESHOLD: float = 0.12
CORRIDOR_CENTER_STEER_GAIN_PCT: float = 65.0
REVERSE_ANTI_OSCILLATION_COOLDOWN_FRAMES: int = 10

TURN_COMMIT_SLOPE_RAD: float = 0.48           # ~27 deg near slope triggers hard turn commitment
TURN_COMMIT_EDGE_SLOPE_RAD: float = 0.24
TURN_COMMIT_EDGE_LATERAL_ERR: float = 0.28
TURN_COMMIT_LOCK_WHEEL_RIGHT_PCT: float = 100.0
TURN_COMMIT_LOCK_WHEEL_LEFT_PCT: float = 0.0
TURN_COMMIT_MIN_WHEEL_OFFSET_PCT: float = 34.0
TURN_COMMIT_HOLD_FRAMES: int = 36
TURN_COMMIT_CLEAR_LATERAL_ERR: float = 0.32
TURN_COMMIT_CLEAR_SLOPE_RAD: float = 0.28
TURN_COMMIT_CLEAR_MIN_DASHES: int = 2
TURN_COMMIT_CLEAR_STREAK: int = 3
TURN_COMMIT_OPPOSITE_MIN_DASHES: int = 3
TURN_COMMIT_OPPOSITE_SLOPE_RAD: float = 0.38
TURN_COMMIT_MAX_INSIDE_ERR: float = 0.28
TURN_COMMIT_SPEED_FACTOR: float = 1.0

# Predictive Turn Memory Planner (queues upcoming 90-deg turns & holds 100% full lock)
TURN_MEMORY_CONFIRM_FRAMES: int = 3
TURN_CONFIRM_MIN_CONFIDENCE: float = 0.50
S_CURVE_REVERSAL_ARM_CORRIDOR: float = 1.00
TURN_MEMORY_UPCOMING_SLOPE_RAD: float = 0.38
SHARP_TURN_DETECT_SLOPE_RAD: float = 0.52
TURN_QUEUE_EDGE_X_NORM: float = 0.56
TURN_MEMORY_ACTIVE_EDGE_NORM: float = 0.62
TURN_MEMORY_MIN_BEND_METRIC: float = 0.32
TURN_MEMORY_BUFFER_TTL_SEC: float = 2.6
TURN_MEMORY_EXEC_MAX_SEC: float = 1.5
TURN_MEMORY_STEER_RIGHT_PCT: float = 100.0
TURN_MEMORY_STEER_LEFT_PCT: float = 0.0
TURN_MEMORY_EXIT_MIN_DASHES: int = 2
TURN_MEMORY_EXIT_MAX_LATERAL: float = 0.28
TURN_MEMORY_EXIT_CORRIDOR_NORM: float = 0.42
TURN_MEMORY_EXIT_MAX_SLOPE_RAD: float = 0.24
TURN_MEMORY_EXIT_STREAK: int = 3
TURN_MEMORY_EXEC_SPEED_FACTOR: float = 0.88

# System Latency Compensation (separate real-car vs simulator defaults)
DEFAULT_SYSTEM_LATENCY_MS: float = 0.0
DEFAULT_REAL_CAR_LATENCY_MS: float = 110.0  # 44.5 ms measured RTSP pipeline + ~65.5 ms actuator/UDP margin
DEFAULT_SIM_LATENCY_MS: float = 0.0
MIN_SYSTEM_LATENCY_MS: float = 0.0
MAX_SYSTEM_LATENCY_MS: float = 300.0
LATENCY_COMP_SUBSTEP_SEC: float = 0.015
LATENCY_HISTORY_MAX_LEN: int = 40
LATENCY_SPEED_DERATE_PER_100MS: float = 0.14
LATENCY_SPEED_MIN_SCALE: float = 0.60
LATENCY_STEER_GAIN_DAMP_PER_100MS: float = 0.08
LATENCY_STEER_GAIN_MIN_SCALE: float = 0.70

# Race-smart recovery & fast S-turn flip / straight dropout grace parameters
DEFAULT_ENABLE_AUTO_REVERSE_RECOVERY: bool = False
S_TURN_FLIP_CONFIRM_FRAMES: int = 2
S_TURN_FLIP_MIN_FAR_SLOPE_RAD: float = 0.34
S_TURN_FLIP_MIN_FAR_ERR: float = 0.32
STRAIGHT_DROPOUT_GRACE_FRAMES: int = 3
STRAIGHT_DROPOUT_MAX_SLOPE_RAD: float = 0.20
STRAIGHT_DROPOUT_DAMPING_FACTOR: float = 0.50
# Unified Image-Space Normalized PD + Feedforward Steering Core & Inner-Edge Protection
CORE_PD_KP: float = 0.660
CORE_PD_KD: float = 0.080
CORE_PD_KF: float = 0.140
CORE_PD_LAT_ERR_WEIGHT: float = 0.65
CORE_PD_NEAR_ERR_WEIGHT: float = 0.35
CORE_PD_STEER_GAIN: float = 2.60
CORE_PD_SLOPE_GAIN: float = 0.21
CORE_PD_SPEED_KF_MIN_SCALE: float = 0.55
CORE_PD_SPEED_KF_MAX_SCALE: float = 1.25
CORE_PD_SPEED_REF_MPS: float = 2.0
CORE_PD_DERIVATIVE_CLAMP: float = 4.0
INNER_EDGE_PRE_TURN_FAR_THRESHOLD: float = 0.24
INNER_EDGE_APEX_ERROR_THRESHOLD: float = 0.28
INNER_EDGE_APEX_OUTER_CAP_NORM: float = 0.55
INNER_EDGE_SWING_HOLD_MAX_OPPOSITE_NORM: float = 0.12
BOUNDARY_OVERSHOOT_RELEASE_ERR: float = 0.30
IMAGE_PD_NEAR_KP: float = 128.0
IMAGE_PD_NEAR_KD: float = 3.2
IMAGE_PD_FAR_KF: float = 14.0
IMAGE_PD_KNEE_CURVATURE_BOOST: float = 1.35
IMAGE_PD_BLEND_WEIGHT: float = 0.20

DEFAULT_STANLEY_HEADING_GAIN: float = 0.44
DEFAULT_STANLEY_CTE_GAIN: float = 6.60
DEFAULT_PURE_PURSUIT_GAIN: float = 2.15
STANLEY_SOFTENING_MPS: float = 0.55
STANLEY_NEAR_SLOPE_WEIGHT: float = 0.85
STANLEY_FAR_SLOPE_WEIGHT: float = 0.15
STANLEY_CURVATURE_DELTA_GAIN: float = 0.05
PURE_PURSUIT_MIN_LOOKAHEAD_M: float = 0.48
PURE_PURSUIT_MAX_LOOKAHEAD_M: float = 0.90
PURE_PURSUIT_LOOKAHEAD_GAIN_SEC: float = 0.28
PURE_PURSUIT_MIN_DIST_M: float = 0.15
HYBRID_STANLEY_WEIGHT: float = 0.55
HYBRID_PURE_PURSUIT_WEIGHT: float = 0.45
HYBRID_PID_TRIM_SCALE: float = 0.15
HYBRID_GAIN_SCALE_MIN: float = 0.40
HYBRID_GAIN_SCALE_MAX: float = 1.80

# Slow-In, Fast-Out 3-phase racing speed scheduler & target cruise speed defaults
CORNER_PHASE_STRAIGHT: str = "STRAIGHT"
CORNER_PHASE_BRAKE_ENTRY: str = "BRAKE_ENTRY"
CORNER_PHASE_APEX_ACCEL: str = "APEX_ACCEL"
CORNER_PHASE_REVERSE_RECOVERY: str = "REVERSE_RECOVERY"

# Preview-based longitudinal driving speed states & asymmetric slew / anti-stall control
SPEED_STATE_STRAIGHT: str = "STRAIGHT"
SPEED_STATE_APPROACHING_TURN: str = "APPROACHING_TURN"
SPEED_STATE_TURNING: str = "TURNING"
SPEED_STATE_RECOVERY: str = "RECOVERY"

SPEED_BEND_APPROACH_THRESHOLD: float = 0.26
SPEED_FAR_ERR_APPROACH_THRESHOLD: float = 0.28
SPEED_TURNING_SLOPE_THRESHOLD: float = 0.32
SPEED_TURNING_STEER_RATIO_THRESHOLD: float = 0.36
SPEED_STRAIGHT_MAX_BEND: float = 0.18
SPEED_STRAIGHT_MAX_NEAR_ERR: float = 0.22
SPEED_STRAIGHT_MAX_FAR_ERR: float = 0.22
SPEED_STRAIGHT_MAX_STEER_RATIO: float = 0.22
SPEED_STRAIGHT_MIN_CONFIDENCE: float = 0.65
SPEED_STRAIGHT_HYSTERESIS_FRAMES: int = 6
SPEED_BEND_WEIGHT: float = 0.46
SPEED_NEAR_ERR_WEIGHT: float = 0.28
SPEED_STEER_DEMAND_WEIGHT: float = 0.26
SPEED_APPROACH_CAP_FRACTION: float = 0.62
SPEED_MAX_DECEL_PCT_PER_SEC: float = 220.0
SPEED_MAX_ACCEL_PCT_PER_SEC: float = 68.0
ANTI_STALL_STEER_THRESHOLD_RATIO: float = 0.55
ANTI_STALL_FLOOR_RATIO: float = 0.72
ANTI_STALL_MIN_CONFIDENCE: float = 0.50
DEFAULT_REAL_MAX_STRAIGHT_SPEED_PCT: float = 30.0
DEFAULT_REAL_TARGET_CRUISE_SPEED_PCT: float = 28.0
DEFAULT_REAL_MIN_CURVE_SPEED_PCT: float = 16.0
DEFAULT_REAL_MAX_SAFE_CORNER_SPEED_PCT: float = 24.0
CONFIDENCE_SPEED_FLOOR_RATIO: float = 0.35
CONFIDENCE_FULL_SPEED_THRESHOLD: float = 0.70
BRIEF_LOSS_CRAWL_MAX_SEC: float = 0.24
BRIEF_LOSS_CRAWL_RATIO: float = 0.52
HIGH_SPEED_THRESHOLD_PCT: float = 50.0
HIGH_SPEED_EARLY_BRAKE_MIN_SCALE: float = 0.65
STRAIGHT_HIGH_SPEED_MIN_DASHES: int = 3
MAX_SAFE_CORNER_SPEED_PCT: float = 48.0
PRE_TURN_BRAKE_PULSE_SPEED_TRIGGER_PCT: float = 68.0
PRE_TURN_BRAKE_PULSE_FRAMES: int = 2
PRE_TURN_BRAKE_PULSE_SPEED_PCT: float = 18.0

BRAKE_ENTRY_FAR_SLOPE_RAD: float = 0.76
BRAKE_ENTRY_CURV_DELTA_RAD: float = 0.48
BRAKE_ENTRY_CURVATURE_THRESHOLD: float = 0.66
BRAKE_ENTRY_MAX_SLOPE_RAD: float = 1.25
BRAKE_ENTRY_MAX_DELTA_RAD: float = 0.90
BRAKE_ENTRY_DEMAND_FLOOR: float = 0.30
APEX_MIN_NEAR_SLOPE_RAD: float = 0.18
APEX_STRAIGHTENING_RATIO: float = 0.94
APEX_MAX_LATERAL_ERROR: float = 0.45
APEX_ACCEL_MIN_FRACTION: float = 0.76
APEX_ACCEL_MAX_FRACTION: float = 1.00
APEX_ERROR_TRIM_WEIGHT: float = 0.25
STRAIGHT_MAX_SLOPE_RAD: float = 0.24
STRAIGHT_MAX_CURVATURE: float = 0.25

DEFAULT_TARGET_CRUISE_SPEED_PCT: float = 88.0
MIN_TARGET_CRUISE_SPEED_PCT: float = 20.0
MAX_TARGET_CRUISE_SPEED_PCT: float = 100.0
MASTER_SPEED_STRAIGHT_RATIO: float = 1.08
MASTER_SPEED_CURVE_RATIO: float = 0.48
MASTER_SPEED_MIN_CURVE_FLOOR_PCT: float = 18.0
MASTER_SPEED_MIN_CURVE_CAP_PCT: float = 55.0
MASTER_SPEED_PRESETS: Tuple[Tuple[str, int], ...] = (
    ("Slow", 40),
    ("Normal", 65),
    ("Fast", 85),
    ("Turbo", 100),
)
CRUISE_STRAIGHT_BOOST_FACTOR: float = 1.08
DEFAULT_MAX_STRAIGHT_SPEED_PCT: float = 95.0
DEFAULT_MIN_CURVE_SPEED_PCT: float = 42.0
SPEED_ERROR_WEIGHT: float = 0.48
SPEED_CURVATURE_WEIGHT: float = 0.40
SPEED_SLOPE_RATE_WEIGHT: float = 0.12
SPEED_SLOPE_RATE_NORMALIZER: float = 3.0
LOW_CONFIDENCE_SPEED_FACTOR: float = 0.75
LOST_LANE_SPEED_PCT: float = 0.0
MANUAL_STEER_STEP_PCT: float = 50.0
MANUAL_DRIVE_SPEED_PCT: float = 60.0
MANUAL_REVERSE_SPEED_PCT: float = -78.0

# Anti-oscillation guard, adaptive steering authority & Driving State Machine
DRIVE_STATE_NORMAL: str = "NORMAL_DRIVE"
DRIVE_STATE_STABILIZE: str = "STABILIZE"
DRIVE_STATE_RECOVERY_REVERSE: str = "RECOVERY_REVERSE"
DRIVE_STATE_SHORT_REVERSE_REACQUIRE: str = "SHORT_REVERSE_REACQUIRE"
DRIVE_STATE_REACQUIRE: str = "REACQUIRE"

SHORT_REVERSE_PAUSE_FRAMES: int = 2
SHORT_REVERSE_MIN_DASHES_EXIT: int = 2
SHORT_REVERSE_EXIT_MAX_LATERAL: float = 0.55
SHORT_REVERSE_MAX_FRAMES: int = 20

STEERING_MAX_SLEW_PER_STEP_PCT: float = 14.0
STEERING_CORNER_SLEW_PER_STEP_PCT: float = 24.0
STEERING_STABILIZE_SLEW_PER_STEP_PCT: float = 24.0
STEERING_STABILIZE_EMA_ALPHA: float = 0.45
CORNER_FULL_AUTHORITY_SLOPE_RAD: float = 0.35
CORNER_FULL_AUTHORITY_CURVATURE: float = 0.38
CORNER_FULL_AUTHORITY_ERROR: float = 0.45
OSCILLATION_WINDOW_FRAMES: int = 10
OSCILLATION_MIN_DELTA_PCT: float = 6.5
OSCILLATION_REVERSAL_THRESHOLD: int = 4
STABILIZE_LATERAL_ERROR_THRESHOLD: float = 0.86
STABILIZE_BORDER_PROXIMITY_THRESHOLD: float = 1.05
STABILIZE_SPEED_PCT: float = 42.0
STABILIZE_EXIT_ERROR_THRESHOLD: float = 0.38
STABILIZE_STEADY_FRAMES_REQUIRED: int = 6

# Controlled brisk off-track / lost-lane counter-steer reverse recovery parameters
OFF_TRACK_TRIGGER_FRAMES: int = 2
LOST_LANE_TRIGGER_FRAMES: int = 10
RECOVERY_REVERSE_SPEED_PCT: float = -72.0
RECOVERY_COUNTER_STEER_OFFSET_PCT: float = 48.0
RECOVERY_REENTRY_STEER_OFFSET_PCT: float = 42.0
RECOVERY_MIN_REVERSE_FRAMES: int = 6
RECOVERY_MAX_REVERSE_FRAMES: int = 24
RECOVERY_EXIT_MAX_LATERAL_ERROR: float = 0.55
RECOVERY_EXIT_MAX_HEADING_RAD: float = 0.55
RECOVERY_MAX_RETRIES: int = 3
REACQUIRE_PAUSE_FRAMES: int = 2
REACQUIRE_STEADY_FRAMES: int = 5
REACQUIRE_MAX_FRAMES: int = 65
REACQUIRE_SPEED_PCT: float = 40.0
SPEED_RAMP_UP_FRAMES: int = 12
SPEED_RAMP_MIN_FACTOR: float = 0.50

# Control modes
MODE_AUTONOMOUS: str = "AUTONOMOUS"
MODE_MANUAL: str = "MANUAL"
MODE_STOPPED: str = "STOPPED"

# ==============================================================================
# 5. INTERACTIVE FPV RACING SIMULATOR CONSTANTS
# ==============================================================================
RACE_DURATION_SEC: float = 60.0
SIM_DT_SEC: float = 1.0 / DEFAULT_VIDEO_FPS
SIM_MIN_DT_SEC: float = 1e-4
SIM_MAX_DT_SEC: float = 0.1
SIM_FPV_WIDTH: int = 640
SIM_FPV_HEIGHT: int = 480
SIM_MINIMAP_SIZE_PX: int = 240

# Track geometry (meters in top-down world space)
SIM_TRACK_CONTROL_POINTS: Tuple[Tuple[float, float], ...] = (
    (0.4, 0.0),
    (2.4, 0.0),
    (4.6, 0.0),
    (6.2, 0.3),
    (6.9, 1.4),
    (6.6, 2.9),
    (5.4, 3.7),
    (4.0, 3.5),
    (3.1, 2.4),
    (1.8, 2.3),
    (0.7, 3.4),
    (-0.7, 3.6),
    (-1.7, 2.6),
    (-1.6, 1.1),
    (-0.8, 0.2),
)
SIM_CATMULL_ROM_MATRIX: Tuple[Tuple[float, float, float, float], ...] = (
    (0.0, 2.0, 0.0, 0.0),
    (-1.0, 0.0, 1.0, 0.0),
    (2.0, -5.0, 4.0, -1.0),
    (-1.0, 3.0, -3.0, 1.0),
)
SIM_TRACK_LANE_WIDTH_M: float = 1.05
SIM_TRACK_BORDER_WIDTH_M: float = 0.06
SIM_TRACK_DASH_WIDTH_M: float = 0.045
SIM_TRACK_DASH_LENGTH_M: float = 0.24
SIM_TRACK_DASH_GAP_M: float = 0.22
SIM_TRACK_SAMPLE_POINTS: int = 900
SIM_SPLINE_SAMPLES_PER_SEG: int = 40
SIM_MIN_MAT_THICKNESS_PX: int = 10
SIM_OFF_TRACK_MARGIN_RATIO: float = 0.52
SIM_WORLD_PIXELS_PER_METER: float = 120.0
SIM_WORLD_PADDING_M: float = 1.60
SIM_MAT_OUTER_MARGIN_M: float = 0.35
SIM_TRAIL_MAX_POINTS: int = 180
SIM_LAP_HALFWAY_CHECKPOINT: float = 0.45
SIM_LAP_HALFWAY_UPPER_CHECKPOINT: float = 0.75
SIM_LAP_WRAP_HIGH_THRESHOLD: float = 0.85
SIM_LAP_WRAP_LOW_THRESHOLD: float = 0.15

# Car bicycle / Ackermann kinematics (high-lock steering & crisp reverse authority)
SIM_CAR_WHEELBASE_M: float = 0.24
SIM_CAR_MAX_SPEED_MPS: float = 2.4
SIM_CAR_MAX_REVERSE_MPS: float = 2.0
SIM_CAR_MAX_STEER_RAD: float = 0.74
SIM_CAR_ACCEL_RESPONSE: float = 6.5
SIM_CAR_STEER_RESPONSE: float = 16.0

# Real physical mini WiFi RC car measured chassis dimensions & piecewise speed curve
REAL_CAR_WHEELBASE_M: float = 0.040
MIN_REAL_WHEELBASE_M: float = 0.020
MAX_REAL_WHEELBASE_M: float = 0.300
REAL_CAR_MAX_STEER_DEG: float = 17.8
REAL_CAR_MAX_STEER_RAD: float = math.radians(REAL_CAR_MAX_STEER_DEG)
REAL_CAMERA_HEIGHT_M: float = 0.030
REAL_TRACK_LANE_WIDTH_M: float = 0.100
REAL_CAR_MAX_SPEED_MPS: float = 0.68
REAL_CAR_MAX_REVERSE_MPS: float = 0.38
REAL_CAR_SPEED_CURVE_POINTS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),
    (5.0, 0.0),
    (30.0, 0.27),
    (60.0, 0.50),
    (100.0, 0.68),
)

# Virtual FPV low-mounted wide-angle camera parameters (matched to 1.05 m metric lane)
SIM_CAMERA_HEIGHT_M: float = 0.48
SIM_CAMERA_PITCH_RAD: float = 0.03
SIM_CAMERA_HFOV_DEG: float = 100.0
SIM_CAMERA_NEAR_PLANE_M: float = 0.25
SIM_CAMERA_FAR_PLANE_M: float = 6.50
SIM_MIN_RAY_TAN: float = 1e-4


@dataclass(frozen=True)
class ChassisKinematicsProfile:
    """Immutable vehicle geometry and speed-mapping profile separating real RC car from simulator.

    input: name (str), wheelbase_m (float), max_steer_rad (float), camera_height_m (float), lane_width_m (float), max_speed_mps (float), max_reverse_mps (float), camera_hfov_deg (float), speed_curve_points (Tuple[Tuple[float, float], ...])
    output: immutable ChassisKinematicsProfile with piecewise speed_pct_to_mps interpolation
    """

    name: str
    wheelbase_m: float
    max_steer_rad: float
    camera_height_m: float
    lane_width_m: float
    max_speed_mps: float
    max_reverse_mps: float
    camera_hfov_deg: float
    speed_curve_points: Tuple[Tuple[float, float], ...]

    def speed_pct_to_mps(self, speed_pct: float) -> float:
        """Interpolate commanded speed percentage into physical vehicle velocity in meters per second.

        input: speed_pct (float) commanded throttle percentage in [-100.0, 100.0]
        output: estimated vehicle longitudinal velocity in m/s
        """
        val = float(speed_pct)
        if not math.isfinite(val):
            return 0.0
        if val < 0.0:
            clamped_rev = max(SPEED_PERCENT_MIN_REVERSE, val)
            return (clamped_rev / PERCENT_SCALE) * self.max_reverse_mps
        clamped_fwd = min(SPEED_PERCENT_MAX, val)
        pts = self.speed_curve_points
        if not pts:
            return (clamped_fwd / PERCENT_SCALE) * self.max_speed_mps
        if clamped_fwd <= pts[0][0]:
            return float(pts[0][1])
        for idx in range(len(pts) - 1):
            x0, y0 = pts[idx]
            x1, y1 = pts[idx + 1]
            if clamped_fwd <= x1:
                span = max(EPSILON_SAFE_DIV, x1 - x0)
                t = (clamped_fwd - x0) / span
                return float(y0 + t * (y1 - y0))
        return float(pts[-1][1])


REAL_CHASSIS_PROFILE: ChassisKinematicsProfile = ChassisKinematicsProfile(
    name="REAL_MINI_RC",
    wheelbase_m=REAL_CAR_WHEELBASE_M,
    max_steer_rad=REAL_CAR_MAX_STEER_RAD,
    camera_height_m=REAL_CAMERA_HEIGHT_M,
    lane_width_m=REAL_TRACK_LANE_WIDTH_M,
    max_speed_mps=REAL_CAR_MAX_SPEED_MPS,
    max_reverse_mps=REAL_CAR_MAX_REVERSE_MPS,
    camera_hfov_deg=SIM_CAMERA_HFOV_DEG,
    speed_curve_points=REAL_CAR_SPEED_CURVE_POINTS,
)

SIM_CHASSIS_PROFILE: ChassisKinematicsProfile = ChassisKinematicsProfile(
    name="SIMULATOR",
    wheelbase_m=SIM_CAR_WHEELBASE_M,
    max_steer_rad=SIM_CAR_MAX_STEER_RAD,
    camera_height_m=SIM_CAMERA_HEIGHT_M,
    lane_width_m=SIM_TRACK_LANE_WIDTH_M,
    max_speed_mps=SIM_CAR_MAX_SPEED_MPS,
    max_reverse_mps=SIM_CAR_MAX_REVERSE_MPS,
    camera_hfov_deg=SIM_CAMERA_HFOV_DEG,
    speed_curve_points=((0.0, 0.0), (PERCENT_SCALE, SIM_CAR_MAX_SPEED_MPS)),
)

# Simulator backdrop & mini-map rendering constants
SIM_BACKDROP_WALL_SPLIT_RATIO: float = 0.58
SIM_BACKDROP_LAMP_COLOR_BGR: Tuple[int, int, int] = (235, 240, 245)
SIM_BACKDROP_LAMP_Y0_PX: int = 8
SIM_BACKDROP_LAMP_Y1_PX: int = 26
SIM_BACKDROP_LAMP1_X_START_RATIO: float = 0.12
SIM_BACKDROP_LAMP1_X_END_RATIO: float = 0.24
SIM_BACKDROP_LAMP2_X_START_RATIO: float = 0.68
SIM_BACKDROP_LAMP2_X_END_RATIO: float = 0.80
SIM_BACKDROP_DESK1_X0_PX: int = 25
SIM_BACKDROP_DESK1_X1_PX: int = 185
SIM_BACKDROP_DESK1_Y_RATIO: float = 0.48
SIM_BACKDROP_DESK1_BOTTOM_PAD_PX: int = 8
SIM_BACKDROP_DESK1_COLOR_BGR: Tuple[int, int, int] = (68, 66, 64)
SIM_BACKDROP_DESK2_RIGHT_INSET_PX: int = 210
SIM_BACKDROP_DESK2_EDGE_INSET_PX: int = 30
SIM_BACKDROP_DESK2_Y_RATIO: float = 0.42
SIM_BACKDROP_DESK2_BOTTOM_PAD_PX: int = 6
SIM_BACKDROP_DESK2_COLOR_BGR: Tuple[int, int, int] = (58, 56, 54)
SIM_BACKDROP_HORIZON_COLOR_BGR: Tuple[int, int, int] = (48, 48, 48)
SIM_MINIMAP_ARROW_LEN_PX: float = 14.0
SIM_MINIMAP_CAR_OUTLINE_R_PX: int = 6
SIM_MINIMAP_CAR_INNER_R_PX: int = 4
SIM_MINIMAP_ARROW_TIP_LENGTH: float = 0.45
SIM_MINIMAP_LABEL_X_PX: int = 8
SIM_MINIMAP_LABEL_Y_PX: int = 18
SIM_MINIMAP_LABEL_FONT_SCALE: float = 0.46
SIM_MINIMAP_MARGIN_PX: float = 24.0
SIM_MINIMAP_Y_BIAS_PX: float = 6.0
SIM_MINIMAP_MIN_LANE_THICK_PX: int = 8
SIM_MINIMAP_BORDER_EXTRA_PX: int = 3
SIM_MINIMAP_START_LINE_THICK_PX: int = 3
SIM_MINIMAP_SPAN_EPSILON: float = 1e-3
COLOR_OFF_TRACK_BGR: Tuple[int, int, int] = (45, 60, 255)
COLOR_MINIMAP_FRAME_BGR: Tuple[int, int, int] = (70, 95, 120)

# Simulator Sim-to-Real hardware fidelity mode (170 ms latency queue + camera glare/jitter)
SIM_REALISTIC_LATENCY_MS: float = 170.0
SIM_REALISTIC_NOISE_STD: float = 5.5
SIM_REALISTIC_GLARE_ALPHA: float = 0.14
SIM_REALISTIC_JITTER_MAX_PX: int = 2
SIM_REALISTIC_RNG_SEED: int = 42

# Simulator visual theme identifiers
SIM_THEME_WHITE_MAT: str = "White Mat / Black Lines"
SIM_THEME_DARK_ASPHALT: str = "Dark Asphalt / White Lines"
SIM_THEME_HIGH_CONTRAST_GRAY: str = "High-Contrast Gray"
SIM_AVAILABLE_THEMES: Tuple[str, ...] = (
    SIM_THEME_WHITE_MAT,
    SIM_THEME_DARK_ASPHALT,
    SIM_THEME_HIGH_CONTRAST_GRAY,
)

# ==============================================================================
# 6. RACE RECORDER & CSV TELEMETRY CONSTANTS
# ==============================================================================
RECORDER_VIDEO_FOURCC: str = "mp4v"
RECORDER_RAW_PREFIX: str = "original"
RECORDER_OVERLAY_PREFIX: str = "overlay"
RECORDER_TELEMETRY_PREFIX: str = "telemetry"
RECORDER_DIAGNOSTICS_PREFIX: str = "diagnostics"
RECORDER_SCREENSHOT_PREFIX: str = "screenshot"
RECORDER_CSV_COLUMNS: Tuple[str, ...] = ("time", "frame", "wheel", "speed")
RECORDER_DIAGNOSTICS_COLUMNS: Tuple[str, ...] = (
    "time",
    "frame",
    "e_near",
    "e_far",
    "bend_metric",
    "confidence",
    "drive_state",
    "steering",
    "speed",
)
RECORDER_TIMESTAMP_FORMAT: str = "%Y%m%d_%H%M%S"
RECORDER_QUEUE_MAX_FRAMES: int = 90

# ==============================================================================
# 7. GUI MISSION CONTROL & TUNING SLIDER CONSTANTS
# ==============================================================================
GUI_WINDOW_TITLE: str = "AUTONOMOUS FPV RC RACER — TESLA AUTOPILOT MISSION CONTROL"
GUI_MIN_WINDOW_WIDTH: int = 1024
GUI_MIN_WINDOW_HEIGHT: int = 620
GUI_DEFAULT_WINDOW_WIDTH: int = 1280
GUI_DEFAULT_WINDOW_HEIGHT: int = 720
GUI_VIDEO_MIN_WIDTH: int = 480
GUI_VIDEO_MIN_HEIGHT: int = 320
GUI_LEFT_DECK_STRETCH: int = 72
GUI_SIDEBAR_STRETCH: int = 28
GUI_SIDEBAR_MIN_WIDTH: int = 300
GUI_SIDEBAR_MAX_WIDTH: int = 380
GUI_SIDEBAR_WIDTH: int = 340
GUI_MINIMAP_DISPLAY_SIZE_PX: int = 176
GUI_REFRESH_INTERVAL_MS: int = 16     # ~60 Hz control/frame poll timer
GUI_DISPLAY_INTERVAL_MS: int = 33     # ~30 Hz smooth UI pixmap repaint matching camera FPS
GUI_TIMER_MIN_IDLE_MS: int = 2        # Minimum event-loop yield preventing QTimer pile-up
MANUAL_UDP_IMMEDIATE_DT_SEC: float = 0.016
GUI_TICK_MIN_DT_SEC: float = 1e-3
GUI_TICK_MAX_DT_SEC: float = 0.1
GUI_FPS_SMOOTH_ALPHA: float = 0.15
GUI_STEERING_WHEEL_SIZE_PX: int = 92
GUI_STEERING_MAX_VISUAL_DEG: float = 110.0

# Live tuning slider ranges and fixed-point scaling
SLIDER_ROI_MIN_PCT: int = int(round(MIN_ROI_TOP_RATIO * PERCENT_SCALE))
SLIDER_ROI_MAX_PCT: int = int(round(MAX_ROI_TOP_RATIO * PERCENT_SCALE))
SLIDER_ROI_DEFAULT_PCT: int = int(round(DEFAULT_ROI_TOP_RATIO * PERCENT_SCALE))
SLIDER_KP_MIN: int = 0
SLIDER_KP_MAX: int = 100
SLIDER_KP_DEFAULT: int = int(round(DEFAULT_PID_KP))
SLIDER_DECIMAL_SCALE: float = 10.0
SLIDER_KI_MIN_TENTHS: int = 0
SLIDER_KI_MAX_TENTHS: int = 50
SLIDER_KI_DEFAULT_TENTHS: int = int(round(DEFAULT_PID_KI * SLIDER_DECIMAL_SCALE))
SLIDER_KD_MIN_TENTHS: int = 0
SLIDER_KD_MAX_TENTHS: int = 150
SLIDER_KD_DEFAULT_TENTHS: int = int(round(DEFAULT_PID_KD * SLIDER_DECIMAL_SCALE))
SLIDER_FF_MIN: int = 0
SLIDER_FF_MAX: int = 60
SLIDER_FF_DEFAULT: int = int(round(DEFAULT_CURVATURE_FF_GAIN))
SLIDER_CRUISE_SPD_MIN: int = int(round(MIN_TARGET_CRUISE_SPEED_PCT))
SLIDER_CRUISE_SPD_MAX: int = int(round(MAX_TARGET_CRUISE_SPEED_PCT))
SLIDER_CRUISE_SPD_DEFAULT: int = int(round(DEFAULT_TARGET_CRUISE_SPEED_PCT))
SLIDER_MAX_SPD_MIN: int = 20
SLIDER_MAX_SPD_MAX: int = 100
SLIDER_MAX_SPD_DEFAULT: int = int(round(DEFAULT_MAX_STRAIGHT_SPEED_PCT))
SLIDER_MIN_SPD_MIN: int = 10
SLIDER_MIN_SPD_MAX: int = 90
SLIDER_MIN_SPD_DEFAULT: int = int(round(DEFAULT_MIN_CURVE_SPEED_PCT))
SLIDER_CONTRAST_MIN: int = int(round(MIN_ADAPTIVE_C_OFFSET))
SLIDER_CONTRAST_MAX: int = int(round(MAX_ADAPTIVE_C_OFFSET))
SLIDER_CONTRAST_DEFAULT: int = int(round(DEFAULT_ADAPTIVE_C_OFFSET))
SLIDER_TRIM_MIN: int = MIN_STEERING_TRIM
SLIDER_TRIM_MAX: int = MAX_STEERING_TRIM
SLIDER_TRIM_DEFAULT: int = DEFAULT_STEERING_TRIM
SLIDER_CAM_OFFSET_MIN: int = int(round(MIN_CAMERA_CENTER_OFFSET_PCT))
SLIDER_CAM_OFFSET_MAX: int = int(round(MAX_CAMERA_CENTER_OFFSET_PCT))
SLIDER_CAM_OFFSET_DEFAULT: int = int(round(DEFAULT_CAMERA_CENTER_OFFSET_PCT))
SLIDER_LATENCY_MIN_MS: int = int(round(MIN_SYSTEM_LATENCY_MS))
SLIDER_LATENCY_MAX_MS: int = int(round(MAX_SYSTEM_LATENCY_MS))
SLIDER_LATENCY_DEFAULT_MS: int = int(round(DEFAULT_SYSTEM_LATENCY_MS))
SLIDER_MAX_RANGE_MIN: int = MIN_STEERING_MAX_RANGE
SLIDER_MAX_RANGE_MAX: int = MAX_STEERING_MAX_RANGE
SLIDER_MAX_RANGE_DEFAULT: int = DEFAULT_STEERING_MAX_RANGE
SLIDER_STEER_NORMAL_MIN: int = MIN_STEERING_MAX_RANGE
SLIDER_STEER_NORMAL_MAX: int = MAX_STEERING_MAX_RANGE
SLIDER_STEER_KNEE_MIN_PCT: int = int(round(MIN_STEERING_KNEE_THRESHOLD * PERCENT_SCALE))
SLIDER_STEER_KNEE_MAX_PCT: int = int(round(MAX_STEERING_KNEE_THRESHOLD * PERCENT_SCALE))
SLIDER_STEER_KNEE_DEFAULT_PCT: int = int(round(DEFAULT_STEERING_KNEE_THRESHOLD * PERCENT_SCALE))
SLIDER_THROTTLE_FLOOR_MIN: int = THROTTLE_FLOOR_FWD_MIN_BYTE
SLIDER_THROTTLE_FLOOR_MAX: int = THROTTLE_FLOOR_FWD_MAX_BYTE
SLIDER_THROTTLE_CEIL_MIN: int = THROTTLE_CEIL_FWD_MIN_BYTE
SLIDER_THROTTLE_CEIL_MAX: int = THROTTLE_CEIL_FWD_MAX_BYTE

# Source identifiers
SOURCE_SIMULATION: str = "Simulation"
SOURCE_VIDEO_FILE: str = "Video File (data/)"
SOURCE_LIVE_RC_CAR: str = "Live RC Car (RTSP/UDP)"
AVAILABLE_SOURCES: Tuple[str, ...] = (
    SOURCE_SIMULATION,
    SOURCE_VIDEO_FILE,
    SOURCE_LIVE_RC_CAR,
)

# ==============================================================================
# 8. HEADLESS EVALUATION & BENCHMARK SCRIPT CONSTANTS
# ==============================================================================
EVAL_DEFAULT_SAMPLES_PER_VIDEO: int = 6
EVAL_SAMPLE_START_FRACTION: float = 0.08
EVAL_SAMPLE_END_FRACTION: float = 0.92
EVAL_TABLE_RULE_WIDTH: int = 86
SIM_VERIFY_SNAPSHOT_DIVISOR: int = 6
SIM_VERIFY_MINIMAP_PAD_PX: int = 10
SIM_VERIFY_TABLE_RULE_WIDTH: int = 96
SIM_RECOVERY_TEST_OFFSET_RATIO: float = 0.72
SIM_RECOVERY_TEST_START_X_M: float = 1.4
SIM_RECOVERY_TEST_YAW_RAD: float = 0.28
SIM_RECOVERY_TEST_MAX_STEPS: int = 240
SIM_BORDER_RIDE_OFFSET_RATIO: float = 0.45
SIM_BORDER_RECOVERY_STEPS: int = 120

# Field calibration wizard (scripts/track_setup.py) constants
TRACK_SETUP_SAMPLE_FRAMES_PER_VIDEO: int = 12
TRACK_SETUP_RATIO_DECIMALS: int = 3
TRACK_SETUP_HORIZON_UPPER_PERCENTILE: float = 12.0
TRACK_SETUP_HORIZON_PAD_RATIO: float = 0.04
TRACK_SETUP_ROW_CONTRAST_WINDOW: int = 5
TRACK_SETUP_CONTRAST_JUMP_FACTOR: float = 0.60
TRACK_SETUP_HARDWARE_PULSE_SEC: float = 0.35
TRACK_SETUP_LATENCY_PROBE_FRAMES: int = 20
TRACK_SETUP_LATENCY_PROBE_TIMEOUT_SEC: float = 4.0
TRACK_SETUP_MOTOR_STEP_BYTE: int = 1
TRACK_SETUP_STEER_TEST_WHEEL_LEFT: float = 0.0
TRACK_SETUP_STEER_TEST_WHEEL_RIGHT: float = 100.0
TRACK_SETUP_TRIM_STEP_BYTE: int = 2
