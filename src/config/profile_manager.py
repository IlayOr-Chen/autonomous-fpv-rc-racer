"""Runtime tunable parameter profile management.

Description:
    Provides the TunableProfile dataclass and ProfileManager persistence helper
    so live GUI slider adjustments and benchmark calibration presets can be
    validated, serialized to JSON, and reloaded deterministically.
"""

from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict

from src.config import settings

logger = logging.getLogger(__name__)


@dataclass
class TunableProfile:
    """Validated container for live-tunable vision and control parameters.

    Description:
        Groups every parameter exposed in the Mission Control GUI tuning
        sidebar and used during benchmark calibration. All fields default to
        named constants in ``src.config.settings``.

    Args:
        roi_top_ratio (float): Fraction of frame height cropped from the top.
        adaptive_block_size (int): Odd window size for local adaptive thresholding.
        adaptive_c_offset (float): Contrast offset subtracted in adaptive threshold.
        polarity_mode (str): Polarity strategy (AUTO, DARK_LINES_ON_LIGHT_ROAD,
            or LIGHT_LINES_ON_DARK_ROAD).
        pid_kp (float): Proportional steering gain.
        pid_ki (float): Integral steering gain.
        pid_kd (float): Derivative steering gain.
        curvature_ff_gain (float): Slope/curvature feedforward steering gain.
        target_cruise_speed_pct (float): Desired average/target cruise speed percentage.
        max_straight_speed_pct (float): Target speed percentage on straightaways.
        min_curve_speed_pct (float): Minimum speed percentage in sharp hairpins.
        stanley_heading_gain (float): Stanley dashed-line heading angle gain ``k_psi``.
        stanley_cte_gain (float): Stanley cross-track error gain ``k_e``.
        pure_pursuit_gain (float): Pure Pursuit geometric lookahead curvature gain.
        steering_trim (int): Hardware UDP steering center trim byte offset in [-20, +20].
        camera_center_offset_pct (float): Camera horizontal mounting offset in [-15.0, +15.0]%.
        invert_steering (bool): Invert hardware UDP left/right steering byte direction.
    """

    roi_top_ratio: float = settings.DEFAULT_PROFILE_ROI_TOP_RATIO
    sim_roi_top_ratio: float = settings.DEFAULT_SIM_ROI_TOP_RATIO
    real_roi_top_ratio: float = settings.DEFAULT_REAL_ROI_TOP_RATIO
    real_car_roi_top_ratio: float = settings.DEFAULT_REAL_CAR_ROI_TOP_RATIO
    adaptive_block_size: int = settings.DEFAULT_ADAPTIVE_BLOCK_SIZE
    adaptive_c_offset: float = settings.DEFAULT_ADAPTIVE_C_OFFSET
    polarity_mode: str = settings.POLARITY_AUTO
    pid_kp: float = settings.DEFAULT_PID_KP
    pid_ki: float = settings.DEFAULT_PID_KI
    pid_kd: float = settings.DEFAULT_PID_KD
    curvature_ff_gain: float = settings.DEFAULT_CURVATURE_FF_GAIN
    target_cruise_speed_pct: float = settings.DEFAULT_TARGET_CRUISE_SPEED_PCT
    max_straight_speed_pct: float = settings.DEFAULT_MAX_STRAIGHT_SPEED_PCT
    min_curve_speed_pct: float = settings.DEFAULT_MIN_CURVE_SPEED_PCT
    stanley_heading_gain: float = settings.DEFAULT_STANLEY_HEADING_GAIN
    stanley_cte_gain: float = settings.DEFAULT_STANLEY_CTE_GAIN
    pure_pursuit_gain: float = settings.DEFAULT_PURE_PURSUIT_GAIN
    steering_trim: int = settings.DEFAULT_PROFILE_STEERING_TRIM
    steering_max_range: int = settings.DEFAULT_PROFILE_STEERING_MAX_RANGE
    steering_normal_left: int = settings.DEFAULT_STEERING_NORMAL_LEFT
    steering_normal_right: int = settings.DEFAULT_STEERING_NORMAL_RIGHT
    steering_max_left: int = settings.DEFAULT_STEERING_MAX_LEFT
    steering_max_right: int = settings.DEFAULT_STEERING_MAX_RIGHT
    steering_knee_threshold: float = settings.DEFAULT_STEERING_KNEE_THRESHOLD
    throttle_min_move_fwd: int = settings.DEFAULT_PROFILE_THROTTLE_MIN_FWD
    throttle_max_fwd: int = settings.THROTTLE_BYTE_MAX_FWD
    throttle_min_move_rev: int = settings.DEFAULT_PROFILE_THROTTLE_MIN_REV
    camera_center_offset_pct: float = settings.DEFAULT_CAMERA_CENTER_OFFSET_PCT
    invert_steering: bool = settings.DEFAULT_INVERT_STEERING
    system_latency_ms: float = settings.DEFAULT_SYSTEM_LATENCY_MS
    real_car_latency_ms: float = settings.DEFAULT_REAL_CAR_LATENCY_MS
    sim_latency_ms: float = settings.DEFAULT_SIM_LATENCY_MS
    enable_auto_reverse_recovery: bool = settings.DEFAULT_ENABLE_AUTO_REVERSE_RECOVERY
    real_wheelbase_m: float = settings.REAL_CAR_WHEELBASE_M
    real_max_straight_speed_pct: float = settings.DEFAULT_REAL_MAX_STRAIGHT_SPEED_PCT
    real_target_cruise_speed_pct: float = settings.DEFAULT_REAL_TARGET_CRUISE_SPEED_PCT
    real_min_curve_speed_pct: float = settings.DEFAULT_REAL_MIN_CURVE_SPEED_PCT
    real_max_safe_corner_speed_pct: float = settings.DEFAULT_REAL_MAX_SAFE_CORNER_SPEED_PCT
    rtsp_backend: str = settings.RTSP_DEFAULT_BACKEND

    @property
    def roi_horizon_ratio(self) -> float:
        """Return calibrated vertical horizon cutoff ratio matching ``roi_top_ratio``.

        input: none
        output: normalized horizon cutoff ratio in [MIN_ROI_TOP_RATIO, MAX_ROI_TOP_RATIO]
        """
        return self.roi_top_ratio

    def __post_init__(self) -> None:
        """Validate and sanitize all parameter bounds after initialization.

        Description:
            Ensures every tunable field remains within safe operating ranges
            and that OpenCV adaptive block size is strictly odd.

        Args:
            None.

        Returns:
            None.
        """
        self.validate()

    def validate(self) -> None:
        """Validate every parameter against safe operational bounds.

        Description:
            Raises ValueError if any parameter violates physical, algorithmic,
            or safety constraints (such as negative PID gains, out-of-range
            speed percentages, or invalid polarity mode).

        Args:
            None.

        Returns:
            None.
        """
        if not (settings.MIN_ROI_TOP_RATIO <= self.roi_top_ratio <= settings.MAX_ROI_TOP_RATIO):
            raise ValueError(
                f"roi_top_ratio must be in [{settings.MIN_ROI_TOP_RATIO}, "
                f"{settings.MAX_ROI_TOP_RATIO}], got {self.roi_top_ratio}."
            )

        if not (
            settings.MIN_ROI_TOP_RATIO
            <= self.sim_roi_top_ratio
            <= settings.MAX_ROI_TOP_RATIO
        ):
            raise ValueError(
                f"sim_roi_top_ratio must be in [{settings.MIN_ROI_TOP_RATIO}, "
                f"{settings.MAX_ROI_TOP_RATIO}], got {self.sim_roi_top_ratio}."
            )

        if not (
            settings.MIN_ROI_TOP_RATIO
            <= self.real_roi_top_ratio
            <= settings.MAX_ROI_TOP_RATIO
        ):
            raise ValueError(
                f"real_roi_top_ratio must be in [{settings.MIN_ROI_TOP_RATIO}, "
                f"{settings.MAX_ROI_TOP_RATIO}], got {self.real_roi_top_ratio}."
            )

        if not (
            settings.MIN_ROI_TOP_RATIO
            <= self.real_car_roi_top_ratio
            <= settings.MAX_ROI_TOP_RATIO
        ):
            raise ValueError(
                f"real_car_roi_top_ratio must be in [{settings.MIN_ROI_TOP_RATIO}, "
                f"{settings.MAX_ROI_TOP_RATIO}], got {self.real_car_roi_top_ratio}."
            )

        if (
            self.adaptive_block_size < settings.MIN_ADAPTIVE_BLOCK_SIZE
            or self.adaptive_block_size > settings.MAX_ADAPTIVE_BLOCK_SIZE
            or self.adaptive_block_size % 2 == 0
        ):
            raise ValueError(
                f"adaptive_block_size must be an odd integer in "
                f"[{settings.MIN_ADAPTIVE_BLOCK_SIZE}, {settings.MAX_ADAPTIVE_BLOCK_SIZE}], "
                f"got {self.adaptive_block_size}."
            )

        if not (settings.MIN_ADAPTIVE_C_OFFSET <= self.adaptive_c_offset <= settings.MAX_ADAPTIVE_C_OFFSET):
            raise ValueError(
                f"adaptive_c_offset must be in [{settings.MIN_ADAPTIVE_C_OFFSET}, "
                f"{settings.MAX_ADAPTIVE_C_OFFSET}], got {self.adaptive_c_offset}."
            )

        if self.polarity_mode not in settings.VALID_POLARITY_MODES:
            raise ValueError(
                f"polarity_mode must be one of {settings.VALID_POLARITY_MODES}, "
                f"got '{self.polarity_mode}'."
            )

        if self.rtsp_backend not in settings.VALID_RTSP_BACKENDS:
            raise ValueError(
                f"rtsp_backend must be one of {settings.VALID_RTSP_BACKENDS}, "
                f"got '{self.rtsp_backend}'."
            )

        for name, value in (
            ("pid_kp", self.pid_kp),
            ("pid_ki", self.pid_ki),
            ("pid_kd", self.pid_kd),
            ("curvature_ff_gain", self.curvature_ff_gain),
            ("stanley_heading_gain", self.stanley_heading_gain),
            ("stanley_cte_gain", self.stanley_cte_gain),
            ("pure_pursuit_gain", self.pure_pursuit_gain),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be a finite non-negative number, got {value}.")

        if not (
            settings.MIN_TARGET_CRUISE_SPEED_PCT
            <= self.target_cruise_speed_pct
            <= settings.MAX_TARGET_CRUISE_SPEED_PCT
        ):
            raise ValueError(
                f"target_cruise_speed_pct must be in [{settings.MIN_TARGET_CRUISE_SPEED_PCT}, "
                f"{settings.MAX_TARGET_CRUISE_SPEED_PCT}], got {self.target_cruise_speed_pct}."
            )

        if not (settings.SPEED_PERCENT_MIN <= self.min_curve_speed_pct <= settings.SPEED_PERCENT_MAX):
            raise ValueError(
                f"min_curve_speed_pct must be in [{settings.SPEED_PERCENT_MIN}, "
                f"{settings.SPEED_PERCENT_MAX}], got {self.min_curve_speed_pct}."
            )

        if not (settings.SPEED_PERCENT_MIN <= self.max_straight_speed_pct <= settings.SPEED_PERCENT_MAX):
            raise ValueError(
                f"max_straight_speed_pct must be in [{settings.SPEED_PERCENT_MIN}, "
                f"{settings.SPEED_PERCENT_MAX}], got {self.max_straight_speed_pct}."
            )

        if self.min_curve_speed_pct > self.max_straight_speed_pct:
            raise ValueError(
                "min_curve_speed_pct cannot exceed max_straight_speed_pct "
                f"({self.min_curve_speed_pct} > {self.max_straight_speed_pct})."
            )

        if not (settings.MIN_STEERING_TRIM <= self.steering_trim <= settings.MAX_STEERING_TRIM):
            raise ValueError(
                f"steering_trim must be in [{settings.MIN_STEERING_TRIM}, "
                f"{settings.MAX_STEERING_TRIM}], got {self.steering_trim}."
            )

        if not (
            settings.MIN_STEERING_MAX_RANGE
            <= self.steering_max_range
            <= settings.MAX_STEERING_MAX_RANGE
        ):
            raise ValueError(
                f"steering_max_range must be in [{settings.MIN_STEERING_MAX_RANGE}, "
                f"{settings.MAX_STEERING_MAX_RANGE}], got {self.steering_max_range}."
            )

        for name, val in (
            ("steering_normal_left", self.steering_normal_left),
            ("steering_normal_right", self.steering_normal_right),
            ("steering_max_left", self.steering_max_left),
            ("steering_max_right", self.steering_max_right),
        ):
            if not (settings.MIN_STEERING_MAX_RANGE <= val <= settings.MAX_STEERING_MAX_RANGE):
                raise ValueError(
                    f"{name} must be in [{settings.MIN_STEERING_MAX_RANGE}, "
                    f"{settings.MAX_STEERING_MAX_RANGE}], got {val}."
                )

        if self.steering_max_left < self.steering_normal_left:
            raise ValueError(
                f"steering_max_left ({self.steering_max_left}) cannot be less than "
                f"steering_normal_left ({self.steering_normal_left})."
            )
        if self.steering_max_right < self.steering_normal_right:
            raise ValueError(
                f"steering_max_right ({self.steering_max_right}) cannot be less than "
                f"steering_normal_right ({self.steering_normal_right})."
            )

        if not (
            settings.MIN_STEERING_KNEE_THRESHOLD
            <= self.steering_knee_threshold
            <= settings.MAX_STEERING_KNEE_THRESHOLD
        ):
            raise ValueError(
                f"steering_knee_threshold must be in [{settings.MIN_STEERING_KNEE_THRESHOLD}, "
                f"{settings.MAX_STEERING_KNEE_THRESHOLD}], got {self.steering_knee_threshold}."
            )

        if not (
            settings.THROTTLE_FLOOR_FWD_MIN_BYTE
            <= self.throttle_min_move_fwd
            <= settings.THROTTLE_FLOOR_FWD_MAX_BYTE
        ):
            raise ValueError(
                f"throttle_min_move_fwd must be in [{settings.THROTTLE_FLOOR_FWD_MIN_BYTE}, "
                f"{settings.THROTTLE_FLOOR_FWD_MAX_BYTE}], got {self.throttle_min_move_fwd}."
            )

        if not (
            settings.THROTTLE_CEIL_FWD_MIN_BYTE
            <= self.throttle_max_fwd
            <= settings.THROTTLE_CEIL_FWD_MAX_BYTE
        ):
            raise ValueError(
                f"throttle_max_fwd must be in [{settings.THROTTLE_CEIL_FWD_MIN_BYTE}, "
                f"{settings.THROTTLE_CEIL_FWD_MAX_BYTE}], got {self.throttle_max_fwd}."
            )

        if self.throttle_max_fwd <= self.throttle_min_move_fwd:
            raise ValueError(
                f"throttle_max_fwd ({self.throttle_max_fwd}) must exceed "
                f"throttle_min_move_fwd ({self.throttle_min_move_fwd})."
            )

        if not (
            settings.THROTTLE_FLOOR_REV_MIN_BYTE
            <= self.throttle_min_move_rev
            <= settings.THROTTLE_FLOOR_REV_MAX_BYTE
        ):
            raise ValueError(
                f"throttle_min_move_rev must be in [{settings.THROTTLE_FLOOR_REV_MIN_BYTE}, "
                f"{settings.THROTTLE_FLOOR_REV_MAX_BYTE}], got {self.throttle_min_move_rev}."
            )

        if not (
            settings.MIN_CAMERA_CENTER_OFFSET_PCT
            <= self.camera_center_offset_pct
            <= settings.MAX_CAMERA_CENTER_OFFSET_PCT
        ):
            raise ValueError(
                f"camera_center_offset_pct must be in "
                f"[{settings.MIN_CAMERA_CENTER_OFFSET_PCT}, "
                f"{settings.MAX_CAMERA_CENTER_OFFSET_PCT}], got {self.camera_center_offset_pct}."
            )

        for lat_name, lat_val in (
            ("system_latency_ms", self.system_latency_ms),
            ("real_car_latency_ms", self.real_car_latency_ms),
            ("sim_latency_ms", self.sim_latency_ms),
        ):
            if not (
                settings.MIN_SYSTEM_LATENCY_MS
                <= lat_val
                <= settings.MAX_SYSTEM_LATENCY_MS
            ):
                raise ValueError(
                    f"{lat_name} must be in "
                    f"[{settings.MIN_SYSTEM_LATENCY_MS}, "
                    f"{settings.MAX_SYSTEM_LATENCY_MS}], got {lat_val}."
                )

        if not (settings.MIN_REAL_WHEELBASE_M <= self.real_wheelbase_m <= settings.MAX_REAL_WHEELBASE_M):
            raise ValueError(
                f"real_wheelbase_m must be in [{settings.MIN_REAL_WHEELBASE_M}, "
                f"{settings.MAX_REAL_WHEELBASE_M}], got {self.real_wheelbase_m}."
            )

        for spd_name, spd_val in (
            ("real_max_straight_speed_pct", self.real_max_straight_speed_pct),
            ("real_target_cruise_speed_pct", self.real_target_cruise_speed_pct),
            ("real_min_curve_speed_pct", self.real_min_curve_speed_pct),
            ("real_max_safe_corner_speed_pct", self.real_max_safe_corner_speed_pct),
        ):
            if not (settings.SPEED_PERCENT_MIN <= spd_val <= settings.SPEED_PERCENT_MAX):
                raise ValueError(
                    f"{spd_name} must be in [{settings.SPEED_PERCENT_MIN}, "
                    f"{settings.SPEED_PERCENT_MAX}], got {spd_val}."
                )

        if self.real_min_curve_speed_pct > self.real_max_straight_speed_pct:
            raise ValueError(
                "real_min_curve_speed_pct cannot exceed real_max_straight_speed_pct "
                f"({self.real_min_curve_speed_pct} > {self.real_max_straight_speed_pct})."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the tunable profile into a plain dictionary.

        Description:
            Converts all dataclass fields into JSON-compatible primitives.

        Args:
            None.

        Returns:
            Dict[str, Any]: Dictionary mapping parameter names to values.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TunableProfile":
        """Construct a validated TunableProfile from a dictionary.

        Description:
            Merges provided keys with default values from ``settings`` so older
            or partial config files remain forward-compatible, then validates.

        Args:
            raw (Dict[str, Any]): Dictionary containing zero or more profile keys.

        Returns:
            TunableProfile: Validated profile instance.
        """
        defaults = cls().to_dict()
        normalized = dict(raw)
        if "roi_horizon_ratio" in normalized and "roi_top_ratio" not in normalized:
            normalized["roi_top_ratio"] = normalized.pop("roi_horizon_ratio")
        unknown_keys = set(normalized.keys()) - set(defaults.keys())
        if unknown_keys:
            raise ValueError(f"Unknown profile keys: {sorted(unknown_keys)}")
        merged = {**defaults, **normalized}
        return cls(**merged)


class ProfileManager:
    """Loads and saves TunableProfile configurations as formatted JSON files.

    Description:
        Encapsulates filesystem serialization so GUI widgets, CLI benchmarks,
        and tests share a single reliable persistence mechanism.
    """

    @staticmethod
    def save(profile: TunableProfile, path: Path = settings.DEFAULT_PROFILE_PATH) -> Path:
        """Persist a TunableProfile to a JSON file on disk.

        Description:
            Validates the profile, creates parent directories if needed, and
            writes indented UTF-8 JSON.

        Args:
            profile (TunableProfile): Profile instance to serialize.
            path (Path): Destination JSON file path.

        Returns:
            Path: Resolved path of the saved configuration file.
        """
        profile.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            json.dump(profile.to_dict(), handle, indent=2)
            handle.write("\n")
        return target

    @staticmethod
    def load(path: Path = settings.DEFAULT_PROFILE_PATH) -> TunableProfile:
        """Load and validate a TunableProfile from a JSON file with graceful corruption fallback.

        input: path (Path) source JSON file path
        output: loaded validated TunableProfile, or default TunableProfile if missing/corrupted JSON
        """
        target = Path(path)
        if not target.exists():
            return TunableProfile()
        try:
            with target.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Malformed or unreadable profile JSON in %s (%s); falling back to defaults.",
                target,
                exc,
            )
            return TunableProfile()
        if not isinstance(data, dict):
            raise ValueError(f"Profile JSON in {target} must be an object.")
        return TunableProfile.from_dict(data)
