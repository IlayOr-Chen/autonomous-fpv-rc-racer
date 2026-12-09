"""Centralized configuration constants for the Autonomous FPV RC Racer.

Description:
    Defines every hardware parameter, UDP protocol byte offset, RTSP stream
    setting, computer-vision threshold, PID controller gain, simulation
    physics constant, race recorder schema, CLI benchmark constant, and GUI
    layout dimension. Centralizing all constants here enforces a strict
    zero-magic-numbers policy across the entire repository.
"""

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

# Safe hardware actuator byte bounds
STEERING_BYTE_CENTER: int = 0x80      # 128 = straight
STEERING_BYTE_MIN: int = 0x40         # 64  = safe max left
STEERING_BYTE_MAX: int = 0xC0         # 192 = safe max right
THROTTLE_BYTE_STOP: int = 0x80        # 128 = stop
THROTTLE_BYTE_MIN_FWD: int = 0x84     # 132 = overcome static motor friction (forward)
THROTTLE_BYTE_MAX_FWD: int = 0xB8     # 184 = safe max forward speed (+56)
THROTTLE_BYTE_MIN_REV: int = 0x7A     # 122 = overcome static motor friction (reverse)
THROTTLE_BYTE_MAX_REV: int = 0x48     # 72  = brisk safe max reverse (-56, symmetric)

# Heartbeat & safety shutdown timing
HEARTBEAT_FREQUENCY_HZ: float = 20.0
HEARTBEAT_INTERVAL_SEC: float = 1.0 / HEARTBEAT_FREQUENCY_HZ  # 0.05 s
SAFETY_STOP_PACKET_COUNT: int = 10
SAFETY_STOP_INTERVAL_SEC: float = 0.02
UDP_SOCKET_TIMEOUT_SEC: float = 0.25

# Threaded latest-frame grabber settings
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
VISION_WORKING_WIDTH_PX: int = 320
VISION_MIN_WORKING_HEIGHT_PX: int = 48
DEFAULT_ROI_TOP_RATIO: float = 0.55   # Keep bottom 45% to exclude room clutter & shoes
MIN_ROI_TOP_RATIO: float = 0.25
MAX_ROI_TOP_RATIO: float = 0.75
ROI_BOTTOM_MARGIN_RATIO: float = 0.99
FAR_FIELD_IGNORE_TOP_RATIO: float = 0.14  # Mask top 14% of ROI to exclude distant curves/loops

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

# Polarity sampling patch (relative to ROI dimensions, centered near bottom)
ROAD_PATCH_Y_START_RATIO: float = 0.68
ROAD_PATCH_Y_END_RATIO: float = 0.96
ROAD_PATCH_X_START_RATIO: float = 0.25
ROAD_PATCH_X_END_RATIO: float = 0.75
POLARITY_BRIGHTNESS_THRESHOLD: float = 128.0
POLARITY_HYSTERESIS_MARGIN: float = 12.0

# Gradient magnitude (Sobel / Canny) & morphological road isolation
SOBEL_KERNEL_SIZE: int = 3
SOBEL_MAGNITUDE_THRESHOLD: int = 32
CANNY_LOW_THRESHOLD: int = 45
CANNY_HIGH_THRESHOLD: int = 135
MORPH_OPEN_KERNEL_SIZE: int = 3
MORPH_CLOSE_KERNEL_SIZE: int = 5
ROAD_SURFACE_BASE_TOLERANCE: float = 42.0
ROAD_SURFACE_MAD_MULTIPLIER: float = 2.8
ROAD_SURFACE_MAX_TOLERANCE: float = 65.0
ROAD_MASK_DOWNSCALE: float = 0.5
ROAD_MASK_MIN_DOWNSCALE_W: int = 32
ROAD_MASK_MIN_DOWNSCALE_H: int = 16
ROAD_CLOSE_KERNEL_W: int = 17
ROAD_CLOSE_KERNEL_H: int = 9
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

# Segment-by-segment dashed-line slope & ground-plane curvature estimation
MIN_POINTS_FOR_SLOPE: int = 2
MIN_DASH_POINTS_FOR_SLOPE: int = 3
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
COLOR_TARGET_RETICLE_BGR: Tuple[int, int, int] = (60, 220, 255)
COLOR_HORIZON_LINE_BGR: Tuple[int, int, int] = (120, 120, 255)
COLOR_HUD_TEXT_BGR: Tuple[int, int, int] = (245, 248, 255)
COLOR_HUD_BG_BGR: Tuple[int, int, int] = (18, 22, 30)
COLOR_DEBUG_ROAD_BGR: Tuple[int, int, int] = (55, 32, 18)
COLOR_DEBUG_EDGE_BGR: Tuple[int, int, int] = (110, 110, 30)
COLOR_DEBUG_MARKING_BGR: Tuple[int, int, int] = (255, 245, 90)
COLOR_DEBUG_BORDER_BGR: Tuple[int, int, int] = (180, 210, 255)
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
HUD_PANEL_WIDTH_PX: int = 385
HUD_PANEL_HEIGHT_PX: int = 136
HUD_PANEL_ALPHA: float = 0.72
HUD_TEXT_OFFSET_X_PX: int = 10
HUD_TEXT_START_Y_PX: int = 22
HUD_TEXT_LINE_STEP_PX: int = 21
HUD_PRIMARY_FONT_SCALE: float = 0.48
HUD_SECONDARY_FONT_SCALE: float = 0.43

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
PID_MIN_DT_SEC: float = 1e-4
PID_MAX_DT_SEC: float = 0.25

# Hybrid Stanley + Pure Pursuit racing steering defaults
DEFAULT_STANLEY_HEADING_GAIN: float = 0.44
DEFAULT_STANLEY_CTE_GAIN: float = 6.60
DEFAULT_PURE_PURSUIT_GAIN: float = 2.15
STANLEY_SOFTENING_MPS: float = 0.55
STANLEY_NEAR_SLOPE_WEIGHT: float = 0.85
STANLEY_FAR_SLOPE_WEIGHT: float = 0.15
STANLEY_CURVATURE_DELTA_GAIN: float = 0.10
PURE_PURSUIT_MIN_LOOKAHEAD_M: float = 0.50
PURE_PURSUIT_MAX_LOOKAHEAD_M: float = 1.05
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
MANUAL_STEER_STEP_PCT: float = 42.0
MANUAL_DRIVE_SPEED_PCT: float = 60.0
MANUAL_REVERSE_SPEED_PCT: float = -78.0

# Anti-oscillation guard, adaptive steering authority & Driving State Machine
DRIVE_STATE_NORMAL: str = "NORMAL_DRIVE"
DRIVE_STATE_STABILIZE: str = "STABILIZE"
DRIVE_STATE_RECOVERY_REVERSE: str = "RECOVERY_REVERSE"
DRIVE_STATE_REACQUIRE: str = "REACQUIRE"

STEERING_MAX_SLEW_PER_STEP_PCT: float = 14.0
STEERING_CORNER_SLEW_PER_STEP_PCT: float = 48.0
STEERING_STABILIZE_SLEW_PER_STEP_PCT: float = 6.5
STEERING_STABILIZE_EMA_ALPHA: float = 0.35
CORNER_FULL_AUTHORITY_SLOPE_RAD: float = 0.35
CORNER_FULL_AUTHORITY_CURVATURE: float = 0.38
CORNER_FULL_AUTHORITY_ERROR: float = 0.45
OSCILLATION_WINDOW_FRAMES: int = 10
OSCILLATION_MIN_DELTA_PCT: float = 4.0
OSCILLATION_REVERSAL_THRESHOLD: int = 4
STABILIZE_LATERAL_ERROR_THRESHOLD: float = 0.76
STABILIZE_BORDER_PROXIMITY_THRESHOLD: float = 0.90
STABILIZE_SPEED_PCT: float = 24.0
STABILIZE_EXIT_ERROR_THRESHOLD: float = 0.38
STABILIZE_STEADY_FRAMES_REQUIRED: int = 8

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

# Virtual FPV low-mounted wide-angle camera parameters (matched to 1.05 m metric lane)
SIM_CAMERA_HEIGHT_M: float = 0.48
SIM_CAMERA_PITCH_RAD: float = 0.03
SIM_CAMERA_HFOV_DEG: float = 100.0
SIM_CAMERA_NEAR_PLANE_M: float = 0.25
SIM_CAMERA_FAR_PLANE_M: float = 6.50
SIM_MIN_RAY_TAN: float = 1e-4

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
RECORDER_SCREENSHOT_PREFIX: str = "screenshot"
RECORDER_CSV_COLUMNS: Tuple[str, ...] = ("time", "frame", "wheel", "speed")
RECORDER_TIMESTAMP_FORMAT: str = "%Y%m%d_%H%M%S"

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
GUI_SIDEBAR_MIN_WIDTH: int = 320
GUI_SIDEBAR_MAX_WIDTH: int = 390
GUI_SIDEBAR_WIDTH: int = 360
GUI_MINIMAP_DISPLAY_SIZE_PX: int = 176
GUI_REFRESH_INTERVAL_MS: int = 33     # ~30 FPS UI refresh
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
