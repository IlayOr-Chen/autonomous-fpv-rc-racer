"""Centralized configuration constants for the Autonomous FPV RC Racer.

Description:
    Defines every hardware parameter, UDP protocol byte offset, RTSP stream
    setting, computer-vision threshold, PID controller gain, simulation
    physics constant, race recorder schema, and GUI layout dimension.
    Centralizing all constants here enforces a strict zero-magic-numbers
    policy across the entire repository.
"""

from pathlib import Path
from typing import Tuple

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
THROTTLE_BYTE_MIN_FWD: int = 0x84     # 132 = overcome static motor friction
THROTTLE_BYTE_MAX_FWD: int = 0xB8     # 184 = safe max forward speed
THROTTLE_BYTE_MAX_REV: int = 0x60     # 96  = safe reverse (manual mode only)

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

# Horizon ROI crop (fraction of frame height cropped from the top)
DEFAULT_ROI_TOP_RATIO: float = 0.55   # Keep bottom 45% to exclude room clutter & shoes
MIN_ROI_TOP_RATIO: float = 0.25
MAX_ROI_TOP_RATIO: float = 0.75
ROI_BOTTOM_MARGIN_RATIO: float = 0.99

# Illumination normalization & adaptive contrast
GAUSSIAN_BLUR_KERNEL_SIZE: int = 5
CLAHE_CLIP_LIMIT: float = 2.5
CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)
DEFAULT_ADAPTIVE_BLOCK_SIZE: int = 31
MIN_ADAPTIVE_BLOCK_SIZE: int = 11
MAX_ADAPTIVE_BLOCK_SIZE: int = 71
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
ROAD_CLOSE_KERNEL_W: int = 17
ROAD_CLOSE_KERNEL_H: int = 9
ROAD_ERODE_KERNEL_SIZE: int = 5
ROAD_ANCHOR_Y_START_RATIO: float = 0.80
ROAD_ANCHOR_X_START_RATIO: float = 0.20
ROAD_ANCHOR_X_END_RATIO: float = 0.80
MIN_ROAD_MASK_AREA_RATIO: float = 0.10

# Bottom-up sliding-window / strip lane tracker
NUM_TRACKING_STRIPS: int = 12
MIN_RUN_WIDTH_PX: int = 3
MAX_RUN_WIDTH_RATIO: float = 0.22
STRIP_ACTIVE_ROW_FRACTION: float = 0.25
PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO: float = 0.34
PERSPECTIVE_TOP_HALF_WIDTH_RATIO: float = 0.14
CENTER_SEARCH_TOLERANCE_RATIO: float = 0.13
BORDER_SEARCH_TOLERANCE_RATIO: float = 0.19
TRIPLET_SYMMETRY_TOLERANCE: float = 0.30
FIT_OUTLIER_RESIDUAL_RATIO: float = 0.09
MIN_LANE_WIDTH_RATIO: float = 0.16
MAX_LANE_WIDTH_RATIO: float = 0.92
MAX_STRIP_STEP_SHIFT_RATIO: float = 0.15
CENTER_FUSION_WEIGHT: float = 0.58
SINGLE_BORDER_CENTER_WEIGHT: float = 0.72
LANE_SMOOTHING_ALPHA: float = 0.38
TURN_MEMORY_DECAY: float = 0.92
MAX_BLIND_FRAMES_MEMORY: int = 20
POLYFIT_DEGREE: int = 2
MIN_POINTS_FOR_QUADRATIC: int = 4

# Segment-by-segment slope & curvature estimation
MIN_POINTS_FOR_SLOPE: int = 2
LOOKAHEAD_POINT_FRACTION: float = 0.45
NEAR_SLOPE_SPLIT_FRACTION: float = 0.45
CURVATURE_SLOPE_WEIGHT: float = 0.65
CURVATURE_DELTA_WEIGHT: float = 0.35
MAX_CURVATURE_NORMALIZER: float = 1.40
HIGH_CURVATURE_THRESHOLD: float = 0.45
HUD_PIP_WIDTH_RATIO: float = 0.28
HUD_PIP_MARGIN_PX: int = 12
OVERLAY_OUTLINE_BGR: Tuple[int, int, int] = (15, 18, 24)

# Tesla-style AR overlay colors (OpenCV BGR format)
COLOR_YELLOW_CENTER_BGR: Tuple[int, int, int] = (0, 235, 255)
COLOR_CYAN_CARPET_BGR: Tuple[int, int, int] = (255, 210, 40)
COLOR_LEFT_BORDER_BGR: Tuple[int, int, int] = (255, 160, 40)
COLOR_RIGHT_BORDER_BGR: Tuple[int, int, int] = (255, 160, 40)
COLOR_DASHED_MARKING_BGR: Tuple[int, int, int] = (255, 255, 180)
COLOR_SLOPE_VECTOR_BGR: Tuple[int, int, int] = (80, 255, 140)
COLOR_TARGET_RETICLE_BGR: Tuple[int, int, int] = (60, 220, 255)
COLOR_HORIZON_LINE_BGR: Tuple[int, int, int] = (120, 120, 255)
COLOR_HUD_TEXT_BGR: Tuple[int, int, int] = (245, 248, 255)
COLOR_HUD_BG_BGR: Tuple[int, int, int] = (18, 22, 30)
CARPET_ALPHA_BLEND: float = 0.24
OVERLAY_LINE_THICKNESS: int = 3
CENTER_LINE_THICKNESS: int = 4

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

# Adaptive speed controller defaults
DEFAULT_MAX_STRAIGHT_SPEED_PCT: float = 68.0
DEFAULT_MIN_CURVE_SPEED_PCT: float = 28.0
SPEED_ERROR_WEIGHT: float = 0.55
SPEED_CURVATURE_WEIGHT: float = 0.45
LOW_CONFIDENCE_SPEED_FACTOR: float = 0.75
LOST_LANE_SPEED_PCT: float = 0.0
MANUAL_STEER_STEP_PCT: float = 38.0
MANUAL_DRIVE_SPEED_PCT: float = 55.0
MANUAL_REVERSE_SPEED_PCT: float = -45.0

# Control modes
MODE_AUTONOMOUS: str = "AUTONOMOUS"
MODE_MANUAL: str = "MANUAL"
MODE_STOPPED: str = "STOPPED"

# ==============================================================================
# 5. INTERACTIVE FPV RACING SIMULATOR CONSTANTS
# ==============================================================================
RACE_DURATION_SEC: float = 60.0
SIM_DT_SEC: float = 1.0 / DEFAULT_VIDEO_FPS
SIM_FPV_WIDTH: int = 640
SIM_FPV_HEIGHT: int = 480
SIM_MINIMAP_SIZE_PX: int = 240

# Track geometry (meters in top-down world space)
SIM_TRACK_LANE_WIDTH_M: float = 1.05
SIM_TRACK_BORDER_WIDTH_M: float = 0.06
SIM_TRACK_DASH_WIDTH_M: float = 0.045
SIM_TRACK_DASH_LENGTH_M: float = 0.24
SIM_TRACK_DASH_GAP_M: float = 0.22
SIM_TRACK_SAMPLE_POINTS: int = 900
SIM_OFF_TRACK_MARGIN_RATIO: float = 0.52
SIM_WORLD_PIXELS_PER_METER: float = 120.0
SIM_WORLD_PADDING_M: float = 1.60
SIM_MAT_OUTER_MARGIN_M: float = 0.35
SIM_TRAIL_MAX_POINTS: int = 180
SIM_LAP_HALFWAY_CHECKPOINT: float = 0.45
SIM_LAP_WRAP_HIGH_THRESHOLD: float = 0.85
SIM_LAP_WRAP_LOW_THRESHOLD: float = 0.15

# Car bicycle / Ackermann kinematics
SIM_CAR_WHEELBASE_M: float = 0.24
SIM_CAR_MAX_SPEED_MPS: float = 2.4
SIM_CAR_MAX_REVERSE_MPS: float = 1.1
SIM_CAR_MAX_STEER_RAD: float = 0.64
SIM_CAR_ACCEL_RESPONSE: float = 5.5
SIM_CAR_STEER_RESPONSE: float = 12.0

# Virtual FPV low-mounted wide-angle camera parameters (matched to 1.05 m metric lane)
SIM_CAMERA_HEIGHT_M: float = 0.48
SIM_CAMERA_PITCH_RAD: float = 0.03
SIM_CAMERA_HFOV_DEG: float = 100.0
SIM_CAMERA_NEAR_PLANE_M: float = 0.25
SIM_CAMERA_FAR_PLANE_M: float = 6.50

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
# 7. GUI MISSION CONTROL CONSTANTS
# ==============================================================================
GUI_WINDOW_TITLE: str = "AUTONOMOUS FPV RC RACER — TESLA AUTOPILOT MISSION CONTROL"
GUI_MIN_WINDOW_WIDTH: int = 1280
GUI_MIN_WINDOW_HEIGHT: int = 780
GUI_SIDEBAR_WIDTH: int = 380
GUI_REFRESH_INTERVAL_MS: int = 33     # ~30 FPS UI refresh
GUI_STEERING_WHEEL_SIZE_PX: int = 150
GUI_STEERING_MAX_VISUAL_DEG: float = 110.0

# Source identifiers
SOURCE_SIMULATION: str = "Simulation"
SOURCE_VIDEO_FILE: str = "Video File (data/)"
SOURCE_LIVE_RC_CAR: str = "Live RC Car (RTSP/UDP)"
AVAILABLE_SOURCES: Tuple[str, ...] = (
    SOURCE_SIMULATION,
    SOURCE_VIDEO_FILE,
    SOURCE_LIVE_RC_CAR,
)
