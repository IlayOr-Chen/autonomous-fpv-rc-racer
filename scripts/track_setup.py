"""Interactive all-in-one field calibration CLI for horizon ROI cutoff and live RC hardware setup.

input: CLI arguments (--horizon and/or --hardware, optional --data-dir, --profile, --dry-run)
output: calibrated horizon ratio, motor floors, steering trim/range, and RTSP latency saved to default_profile.json
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any, Callable, List, Optional, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ProfileManager, TunableProfile, settings
from src.hardware import IsolatedStreamGrabber, LatestFrameGrabber, RCCarDriver, UDPProtocol
from src.vision import ColorAgnosticVisionPipeline


@dataclass(frozen=True)
class HorizonCalibrationResult:
    """Summary of automatic useless-height horizon cutoff estimation from video frames.

    input: cutoff_row_y (int), roi_horizon_ratio (float), frame_height (int), frames_analyzed (int), dash_samples (int)
    output: immutable HorizonCalibrationResult dataclass
    """

    cutoff_row_y: int
    roi_horizon_ratio: float
    frame_height: int
    frames_analyzed: int
    dash_samples: int


def estimate_horizon_cutoff_from_frames(
    frames: Sequence[np.ndarray],
) -> HorizonCalibrationResult:
    """Estimate the optimal vertical horizon cutoff row separating room clutter from road markings.

    input: frames (Sequence[np.ndarray]) non-empty collection of BGR camera frames
    output: HorizonCalibrationResult with calibrated pixel row y and clamped roi_horizon_ratio
    """
    if not frames:
        raise ValueError("At least one BGR frame is required for horizon calibration.")

    first_h = int(frames[0].shape[0])
    probe_profile = TunableProfile(roi_top_ratio=settings.MIN_ROI_TOP_RATIO)
    pipeline = ColorAgnosticVisionPipeline(profile=probe_profile)

    dash_y_ratios: List[float] = []
    texture_ratios: List[float] = []

    for frame in frames:
        if frame is None or frame.size == 0:
            continue
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0 = int(round(float(w) * settings.ROAD_ANCHOR_X_START_RATIO))
        x1 = int(round(float(w) * settings.ROAD_ANCHOR_X_END_RATIO))
        center_band = gray[:, max(0, x0) : max(x0 + 1, x1)]

        # Row-wise horizontal texture/contrast profile separates busy room clutter from uniform mat
        grad_x = cv2.Sobel(center_band, cv2.CV_32F, 1, 0, ksize=settings.SOBEL_KERNEL_SIZE)
        row_energy = np.mean(np.abs(grad_x), axis=1)
        win = settings.TRACK_SETUP_ROW_CONTRAST_WINDOW
        kernel = np.ones(win, dtype=np.float32) / float(win)
        smooth_energy = np.convolve(row_energy, kernel, mode="same")

        min_row = int(round(float(h) * settings.MIN_ROI_TOP_RATIO))
        max_row = int(round(float(h) * settings.MAX_ROI_TOP_RATIO))
        upper_med = float(np.median(smooth_energy[: max(1, min_row)]))
        lower_med = float(np.median(smooth_energy[max_row:]))
        if upper_med > lower_med:
            transition_thr = lower_med + settings.TRACK_SETUP_CONTRAST_JUMP_FACTOR * (
                upper_med - lower_med
            )
            below_rows = np.flatnonzero(smooth_energy[min_row:max_row] <= transition_thr)
            if below_rows.size > 0:
                texture_ratios.append(float(min_row + int(below_rows[0])) / float(max(1, h)))

        vision = pipeline.process(frame)
        if vision.tracking.detected and vision.tracking.dashed_points:
            for _, py in vision.tracking.dashed_points:
                dash_y_ratios.append(float(py) / float(max(1, h)))

    if dash_y_ratios:
        dash_top_ratio = float(
            np.percentile(dash_y_ratios, settings.TRACK_SETUP_HORIZON_UPPER_PERCENTILE)
        ) - settings.TRACK_SETUP_HORIZON_PAD_RATIO
        if texture_ratios:
            tex_ratio = float(np.median(texture_ratios))
            raw_ratio = 0.5 * dash_top_ratio + 0.5 * tex_ratio
        else:
            raw_ratio = dash_top_ratio
    elif texture_ratios:
        raw_ratio = float(np.median(texture_ratios))
    else:
        raw_ratio = settings.DEFAULT_ROI_TOP_RATIO

    clamped_ratio = round(
        max(settings.MIN_ROI_TOP_RATIO, min(settings.MAX_ROI_TOP_RATIO, raw_ratio)),
        settings.TRACK_SETUP_RATIO_DECIMALS,
    )
    cutoff_y = int(round(clamped_ratio * float(first_h)))
    return HorizonCalibrationResult(
        cutoff_row_y=cutoff_y,
        roi_horizon_ratio=clamped_ratio,
        frame_height=first_h,
        frames_analyzed=len(frames),
        dash_samples=len(dash_y_ratios),
    )


class TrackSetupWizard:
    """Orchestrates offline horizon ROI calibration and interactive live RC car hardware setup.

    input: profile_path (Path), data_dir (Path)
    output: initialized TrackSetupWizard ready to run horizon or hardware calibration
    """

    def __init__(
        self,
        profile_path: Path = settings.DEFAULT_PROFILE_PATH,
        data_dir: Path = settings.DATA_DIR,
    ) -> None:
        """Initialize wizard target profile and local recording directory paths.

        input: profile_path (Path), data_dir (Path)
        output: None
        """
        self._profile_path: Path = Path(profile_path)
        self._data_dir: Path = Path(data_dir)

    def run_horizon_calibration(self, dry_run: bool = False) -> HorizonCalibrationResult:
        """Sample frames from recordings in data/, compute horizon cutoff, and persist to JSON.

        input: dry_run (bool) when True skips writing the JSON file
        output: HorizonCalibrationResult with calibrated row y and ratio
        """
        frames = self._sample_frames_from_data_dir()
        if not frames:
            raise FileNotFoundError(
                f"No readable video frames found in {self._data_dir} "
                f"(supported: {settings.SUPPORTED_VIDEO_EXTENSIONS})."
            )
        result = estimate_horizon_cutoff_from_frames(frames)
        print(
            f"[Horizon Calibration] Analyzed {result.frames_analyzed} frames "
            f"({result.dash_samples} dash samples, height={result.frame_height}px)"
        )
        print(
            f"  -> Calibrated cutoff row y = {result.cutoff_row_y}px "
            f"(roi_horizon_ratio = {result.roi_horizon_ratio:.3f})"
        )
        if not dry_run:
            profile = ProfileManager.load(self._profile_path)
            # Persist strictly to real-car horizon fields so calibrating a physical camera never blinds simulator
            profile.real_roi_top_ratio = result.roi_horizon_ratio
            profile.real_car_roi_top_ratio = result.roi_horizon_ratio
            ProfileManager.save(profile, self._profile_path)
            print(
                f"  -> Saved real_roi_top_ratio={profile.real_roi_top_ratio:.3f} "
                f"(sim_roi_top_ratio={profile.sim_roi_top_ratio:.3f} preserved) to {self._profile_path}"
            )
        return result

    def run_hardware_calibration(self, rtsp_url: str = settings.DEFAULT_RTSP_URL) -> TunableProfile:
        """Guide interactive live RC motor floor, steering trim/range, and RTSP latency calibration.

        input: rtsp_url (str) live camera stream URL
        output: calibrated TunableProfile saved cleanly to disk with guaranteed 10x stop safety
        """
        profile = ProfileManager.load(self._profile_path)
        driver = RCCarDriver()
        grabber = LatestFrameGrabber(source=rtsp_url)
        driver.update_calibration(
            steering_trim=profile.steering_trim,
            invert_steering=profile.invert_steering,
            steering_max_range=profile.steering_max_range,
            throttle_min_move_fwd=profile.throttle_min_move_fwd,
            throttle_min_move_rev=profile.throttle_min_move_rev,
            throttle_max_fwd=profile.throttle_max_fwd,
            steering_normal_left=profile.steering_normal_left,
            steering_normal_right=profile.steering_normal_right,
            steering_max_left=profile.steering_max_left,
            steering_max_right=profile.steering_max_right,
            steering_knee_threshold=profile.steering_knee_threshold,
        )

        print("\n=== RC CAR FIELD HARDWARE CALIBRATION WIZARD ===")
        print("Safety: Ctrl+C or exit ALWAYS transmits 10x stop+center UDP packets.\n")
        driver.connect()
        try:
            # Step A: Forward & Reverse Motor Floor Test
            profile.throttle_min_move_fwd = self._calibrate_motor_floor(
                driver=driver,
                direction="FORWARD",
                start_byte=settings.THROTTLE_FLOOR_FWD_MIN_BYTE,
                end_byte=settings.THROTTLE_FLOOR_FWD_MAX_BYTE,
                step=settings.TRACK_SETUP_MOTOR_STEP_BYTE,
                default_byte=profile.throttle_min_move_fwd,
            )
            profile.throttle_min_move_rev = self._calibrate_motor_floor(
                driver=driver,
                direction="REVERSE",
                start_byte=settings.THROTTLE_FLOOR_REV_MAX_BYTE,
                end_byte=settings.THROTTLE_FLOOR_REV_MIN_BYTE,
                step=-settings.TRACK_SETUP_MOTOR_STEP_BYTE,
                default_byte=profile.throttle_min_move_rev,
            )

            # Step B: Steering Trim & Hardware Max-Lock Range Test
            profile.steering_trim, profile.steering_max_range = self._calibrate_steering(
                driver=driver,
                profile=profile,
            )

            # Step C: Live RTSP Latency Probe
            measured_latency = self._probe_rtsp_latency(grabber=grabber, profile=profile)
            if measured_latency is not None:
                profile.real_car_latency_ms = measured_latency

            ProfileManager.save(profile, self._profile_path)
            print(f"\n[Saved] Updated hardware calibration in {self._profile_path}:")
            print(
                f"  throttle_min_move_fwd=0x{profile.throttle_min_move_fwd:02X}, "
                f"throttle_max_fwd=0x{profile.throttle_max_fwd:02X}, "
                f"throttle_min_move_rev=0x{profile.throttle_min_move_rev:02X}, "
                f"steering_trim={profile.steering_trim:+d}, "
                f"knee_L={profile.steering_normal_left}/{profile.steering_max_left}, "
                f"knee_R={profile.steering_normal_right}/{profile.steering_max_right}, "
                f"real_car_latency_ms={profile.real_car_latency_ms:.1f} ms"
            )
            return profile
        except KeyboardInterrupt:
            print("\nCalibration aborted by operator — sending 10x emergency stop packets...")
            driver.emergency_stop()
            return profile
        finally:
            grabber.stop()
            driver.disconnect()

    def _sample_frames_from_data_dir(self) -> List[np.ndarray]:
        """Extract evenly spaced BGR frames from all supported video files inside data_dir.

        input: none
        output: list of sampled BGR frames
        """
        if not self._data_dir.exists():
            return []
        video_paths = sorted(
            p
            for p in self._data_dir.iterdir()
            if p.is_file() and p.suffix.lower() in settings.SUPPORTED_VIDEO_EXTENSIONS
        )
        sampled: List[np.ndarray] = []
        for path in video_paths:
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                cap.release()
                continue
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total <= 0:
                cap.release()
                continue
            start_idx = int(round(total * settings.EVAL_SAMPLE_START_FRACTION))
            end_idx = max(start_idx + 1, int(round(total * settings.EVAL_SAMPLE_END_FRACTION)))
            indices = np.linspace(
                start_idx,
                end_idx,
                min(settings.TRACK_SETUP_SAMPLE_FRAMES_PER_VIDEO, max(1, end_idx - start_idx)),
                dtype=np.int32,
            )
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    sampled.append(frame)
            cap.release()
        return sampled

    @staticmethod
    def _calibrate_motor_floor(
        driver: RCCarDriver,
        direction: str,
        start_byte: int,
        end_byte: int,
        step: int,
        default_byte: int,
    ) -> int:
        """Step raw throttle byte one step at a time until operator confirms wheel movement.

        input: driver (RCCarDriver), direction (str), start_byte (int), end_byte (int), step (int), default_byte (int)
        output: calibrated motor movement floor byte
        """
        print(f"\n--- Step A ({direction} Motor Floor Test) ---")
        print("Place car on racing mat. Press [Enter] to step +1, 'y' once wheels move, or 's' to skip.")
        cur = start_byte
        while (step > 0 and cur <= end_byte) or (step < 0 and cur >= end_byte):
            driver.send_raw_bytes(settings.STEERING_BYTE_CENTER, cur)
            time.sleep(settings.TRACK_SETUP_HARDWARE_PULSE_SEC)
            driver.send_raw_bytes(settings.STEERING_BYTE_CENTER, settings.THROTTLE_BYTE_STOP)
            ans = input(f"  Tested {direction} byte 0x{cur:02X} ({cur}). Did wheels move? [y/N/s]: ").strip().lower()
            if ans == "y":
                return cur
            if ans == "s":
                return default_byte
            cur += step
        return default_byte

    @staticmethod
    def _calibrate_steering(
        driver: RCCarDriver,
        profile: TunableProfile,
    ) -> tuple[int, int]:
        """Interactively verify straight-line steering trim and tightest safe max-lock range.

        input: driver (RCCarDriver), profile (TunableProfile)
        output: tuple of (calibrated_steering_trim, calibrated_steering_max_range)
        """
        print("\n--- Step B (Steering Trim & Max-Lock Range Test) ---")
        trim = profile.steering_trim
        max_range = profile.steering_max_range
        while True:
            driver.update_calibration(
                steering_trim=trim,
                invert_steering=profile.invert_steering,
                steering_max_range=max_range,
                throttle_min_move_fwd=profile.throttle_min_move_fwd,
                throttle_min_move_rev=profile.throttle_min_move_rev,
            )
            driver.send_control(settings.WHEEL_PERCENT_CENTER, settings.REACQUIRE_SPEED_PCT)
            time.sleep(settings.TRACK_SETUP_HARDWARE_PULSE_SEC)
            driver.send_control(settings.WHEEL_PERCENT_CENTER, settings.SPEED_PERCENT_MIN)
            ans = input(
                f"  Trim={trim:+d}, Range=+/-{max_range}. Enter 'l'/'r' to trim, "
                "'+'/'-' to test lock range, or 'ok': "
            ).strip().lower()
            if ans == "l":
                trim = UDPProtocol.clamp_int(
                    trim - settings.TRACK_SETUP_TRIM_STEP_BYTE,
                    settings.MIN_STEERING_TRIM,
                    settings.MAX_STEERING_TRIM,
                )
            elif ans == "r":
                trim = UDPProtocol.clamp_int(
                    trim + settings.TRACK_SETUP_TRIM_STEP_BYTE,
                    settings.MIN_STEERING_TRIM,
                    settings.MAX_STEERING_TRIM,
                )
            elif ans in ("+", "-"):
                delta = settings.TRACK_SETUP_TRIM_STEP_BYTE * (2 if ans == "+" else -2)
                max_range = UDPProtocol.clamp_int(
                    max_range + delta,
                    settings.MIN_STEERING_MAX_RANGE,
                    settings.MAX_STEERING_MAX_RANGE,
                )
                driver.update_calibration(
                    steering_trim=trim,
                    invert_steering=profile.invert_steering,
                    steering_max_range=max_range,
                    throttle_min_move_fwd=profile.throttle_min_move_fwd,
                    throttle_min_move_rev=profile.throttle_min_move_rev,
                )
                driver.send_control(settings.TRACK_SETUP_STEER_TEST_WHEEL_LEFT, settings.SPEED_PERCENT_MIN)
                time.sleep(settings.TRACK_SETUP_HARDWARE_PULSE_SEC)
                driver.send_control(settings.TRACK_SETUP_STEER_TEST_WHEEL_RIGHT, settings.SPEED_PERCENT_MIN)
                time.sleep(settings.TRACK_SETUP_HARDWARE_PULSE_SEC)
                driver.send_control(settings.WHEEL_PERCENT_CENTER, settings.SPEED_PERCENT_MIN)
            else:
                break
        return (trim, max_range)

    @staticmethod
    def _probe_rtsp_latency(
        grabber: LatestFrameGrabber,
        profile: TunableProfile,
    ) -> Optional[float]:
        """Measure live RTSP capture age plus CV processing time to calibrate system_latency_ms.

        input: grabber (LatestFrameGrabber), profile (TunableProfile)
        output: measured total pipeline latency in ms clamped to [0, MAX_SYSTEM_LATENCY_MS], or None if offline
        """
        print("\n--- Step C (Live RTSP Latency Probe) ---")
        if not grabber.start(blocking=True):
            print(f"  RTSP stream offline ({grabber.last_error}); keeping system_latency_ms={profile.system_latency_ms:.1f} ms")
            return None

        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        samples_ms: List[float] = []
        last_id = 0
        deadline = time.monotonic() + settings.TRACK_SETUP_LATENCY_PROBE_TIMEOUT_SEC

        while len(samples_ms) < settings.TRACK_SETUP_LATENCY_PROBE_FRAMES and time.monotonic() < deadline:
            pkt = grabber.read_latest(copy=True)
            if pkt is not None and pkt.frame_id != last_id:
                last_id = pkt.frame_id
                vis = pipeline.process(pkt.frame)
                total_ms = pkt.frame_age_ms + vis.processing_ms + grabber.capture_interval_ms
                samples_ms.append(total_ms)
            else:
                time.sleep(settings.FRAME_GRABBER_POLL_SLEEP_SEC)

        if not samples_ms:
            return None

        median_ms = round(
            max(
                settings.MIN_SYSTEM_LATENCY_MS,
                min(settings.MAX_SYSTEM_LATENCY_MS, float(np.median(samples_ms))),
            ),
            1,
        )
        print(
            f"  -> Measured {len(samples_ms)} live RTSP frames: "
            f"median pipeline latency = {median_ms:.1f} ms"
        )
        return median_ms

    @staticmethod
    def render_stopwatch_panel(
        now_wall_sec: float,
        backend_label: str,
        capture_fps: float,
        frame_age_ms: float,
        dropped_count: int,
    ) -> np.ndarray:
        """Render the high-contrast millisecond clock and sweeping timing bar for glass-to-glass calibration.

        input: now_wall_sec (float), backend_label (str), capture_fps (float), frame_age_ms (float), dropped_count (int)
        output: BGR uint8 stopwatch canvas matching STOPWATCH_PANEL_HEIGHT_PX x STOPWATCH_PANEL_WIDTH_PX
        """
        w = settings.STOPWATCH_PANEL_WIDTH_PX
        h = settings.STOPWATCH_PANEL_HEIGHT_PX
        panel = np.full(
            (h, w, settings.BGR_CHANNEL_COUNT),
            settings.COLOR_HUD_BG_BGR,
            dtype=np.uint8,
        )

        total_ms = int(round(now_wall_sec * settings.MS_PER_SECOND))
        ms_part = total_ms % settings.STOPWATCH_CYCLE_MS
        lt = time.localtime(now_wall_sec)
        clock_text = f"{lt.tm_hour:02d}:{lt.tm_min:02d}:{lt.tm_sec:02d}.{ms_part:03d}"

        cv2.putText(
            panel,
            "LIVE GLASS-TO-GLASS STOPWATCH",
            (settings.STOPWATCH_BAR_MARGIN_X_PX, settings.STOPWATCH_TITLE_Y_PX),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.STOPWATCH_TITLE_FONT_SCALE,
            settings.COLOR_CYAN_CARPET_BGR,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            clock_text,
            (settings.STOPWATCH_BAR_MARGIN_X_PX, settings.STOPWATCH_CLOCK_Y_PX),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.STOPWATCH_CLOCK_FONT_SCALE,
            settings.COLOR_YELLOW_CENTER_BGR,
            settings.STOPWATCH_CLOCK_THICKNESS,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"MS CYCLE: {ms_part:03d} ms",
            (settings.STOPWATCH_BAR_MARGIN_X_PX, settings.STOPWATCH_MS_LABEL_Y_PX),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.STOPWATCH_MS_FONT_SCALE,
            settings.COLOR_HUD_TEXT_BGR,
            2,
            cv2.LINE_AA,
        )

        # Sweeping 1000 ms progress bar with 100 ms tick grid
        bar_x0 = settings.STOPWATCH_BAR_MARGIN_X_PX
        bar_x1 = w - settings.STOPWATCH_BAR_MARGIN_X_PX
        bar_w = max(1, bar_x1 - bar_x0)
        bar_y0 = settings.STOPWATCH_BAR_TOP_Y_PX
        bar_y1 = bar_y0 + settings.STOPWATCH_BAR_HEIGHT_PX
        cv2.rectangle(panel, (bar_x0, bar_y0), (bar_x1, bar_y1), settings.COLOR_DEBUG_BORDER_BGR, 2)
        fill_x = bar_x0 + int(round((float(ms_part) / float(settings.STOPWATCH_CYCLE_MS)) * float(bar_w)))
        cv2.rectangle(
            panel,
            (bar_x0 + 2, bar_y0 + 2),
            (max(bar_x0 + 2, fill_x), bar_y1 - 2),
            settings.COLOR_YELLOW_CENTER_BGR,
            -1,
        )
        for tick_ms in range(0, settings.STOPWATCH_CYCLE_MS + 1, settings.STOPWATCH_TICK_STEP_MS):
            tx = bar_x0 + int(round((float(tick_ms) / float(settings.STOPWATCH_CYCLE_MS)) * float(bar_w)))
            cv2.line(
                panel,
                (tx, bar_y0),
                (tx, bar_y1 + settings.STOPWATCH_TICK_OVERHANG_PX),
                settings.COLOR_HUD_TEXT_BGR,
                1,
            )

        cv2.putText(
            panel,
            f"Backend: {backend_label} | Capture: {capture_fps:.1f} FPS",
            (bar_x0, bar_y1 + settings.STOPWATCH_STATUS1_OFFSET_Y_PX),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.STOPWATCH_STATUS_FONT_SCALE,
            settings.COLOR_HUD_TEXT_BGR,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            f"Internal Age: {frame_age_ms:.1f} ms | Dropped: {dropped_count}",
            (bar_x0, bar_y1 + settings.STOPWATCH_STATUS2_OFFSET_Y_PX),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.STOPWATCH_STATUS_FONT_SCALE,
            settings.COLOR_CYAN_CARPET_BGR,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            "Point RC camera here -> snap phone photo -> press Q",
            (bar_x0, h - settings.STOPWATCH_FOOTER_MARGIN_Y_PX),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.STOPWATCH_FOOTER_FONT_SCALE,
            settings.COLOR_HUD_TEXT_BGR,
            1,
            cv2.LINE_AA,
        )
        return panel

    def run_stopwatch_calibration(
        self,
        rtsp_url: str = settings.DEFAULT_RTSP_URL,
        dry_run: bool = False,
        grabber: Optional[Any] = None,
        display_hook: Optional[Callable[[np.ndarray, int], int]] = None,
        prompt_for_latency: bool = True,
    ) -> float:
        """Display side-by-side millisecond stopwatch + live RC camera feed and save measured glass-to-glass latency.

        input: rtsp_url (str), dry_run (bool), grabber (Optional[Any]), display_hook (Optional[Callable]), prompt_for_latency (bool)
        output: saved real_car_latency_ms float value
        """
        profile = ProfileManager.load(self._profile_path)
        owns_grabber = grabber is None
        active_grabber = (
            IsolatedStreamGrabber(
                source=rtsp_url,
                use_process=True,
                rtsp_backend=profile.rtsp_backend,
            )
            if owns_grabber
            else grabber
        )
        print("\n=== GLASS-TO-GLASS LATENCY STOPWATCH ===")
        print(
            f"Stream: {rtsp_url} | Requested backend={profile.rtsp_backend} | "
            f"Active backend={active_grabber.active_backend_label}"
        )
        print("Point the RC car camera at this window, snap a phone photo, then press Q or ESC.")

        started = active_grabber.start(blocking=False)
        if not started:
            print(f"[Stopwatch] Startup warning: {active_grabber.last_error or 'grabber failed to start'}")

        w = settings.STOPWATCH_PANEL_WIDTH_PX
        h = settings.STOPWATCH_PANEL_HEIGHT_PX
        title = settings.STOPWATCH_WINDOW_TITLE
        connect_start = time.monotonic()
        got_first_frame = False
        timeout_logged = False
        last_logged_backend = active_grabber.active_backend_label
        last_logged_err: Optional[str] = None
        last_live_right: Optional[np.ndarray] = None
        iteration = 0

        if display_hook is None:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(
                title,
                settings.STOPWATCH_WINDOW_WIDTH_PX,
                settings.STOPWATCH_WINDOW_HEIGHT_PX,
            )

        try:
            while True:
                iteration += 1
                pkt = active_grabber.read_latest(copy=False)
                backend_label = active_grabber.active_backend_label
                if backend_label != last_logged_backend:
                    print(f"[Stopwatch] Active backend switched to: {backend_label}")
                    last_logged_backend = backend_label

                cur_err = active_grabber.last_error
                if cur_err and cur_err != last_logged_err:
                    print(f"[Stopwatch] Stream status: {cur_err}")
                    last_logged_err = cur_err

                left_panel = self.render_stopwatch_panel(
                    now_wall_sec=time.time(),
                    backend_label=backend_label,
                    capture_fps=active_grabber.capture_fps,
                    frame_age_ms=active_grabber.frame_age_ms,
                    dropped_count=active_grabber.dropped_frames_count,
                )

                if pkt is not None and pkt.frame is not None and pkt.frame.size > 0:
                    if not got_first_frame:
                        got_first_frame = True
                        wait_s = time.monotonic() - connect_start
                        print(
                            f"[Stopwatch] Live stream locked in {wait_s:.2f}s via {backend_label} "
                            f"({pkt.frame.shape[1]}x{pkt.frame.shape[0]})"
                        )
                    last_live_right = cv2.resize(pkt.frame, (w, h), interpolation=cv2.INTER_LINEAR)
                    right_panel = last_live_right
                elif last_live_right is not None:
                    right_panel = last_live_right
                else:
                    wait_elapsed = time.monotonic() - connect_start
                    right_panel = np.full(
                        (h, w, settings.BGR_CHANNEL_COUNT),
                        settings.COLOR_HUD_BG_BGR,
                        dtype=np.uint8,
                    )
                    if wait_elapsed < settings.STOPWATCH_CONNECT_TIMEOUT_SEC:
                        status_heading = (
                            f"Connecting to stream... ({wait_elapsed:.1f}s / "
                            f"{settings.STOPWATCH_CONNECT_TIMEOUT_SEC:.0f}s)"
                        )
                    else:
                        status_heading = "No live frame after 10s — still retrying..."
                        if not timeout_logged:
                            timeout_logged = True
                            print(
                                f"[Stopwatch] Warning: no frame received after "
                                f"{settings.STOPWATCH_CONNECT_TIMEOUT_SEC:.1f}s "
                                f"(backend={backend_label}, err={cur_err or 'waiting for RTSP packets'})"
                            )
                    cv2.putText(
                        right_panel,
                        status_heading,
                        (settings.STOPWATCH_BAR_MARGIN_X_PX, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        settings.STOPWATCH_STATUS_FONT_SCALE,
                        settings.COLOR_CYAN_CARPET_BGR,
                        2,
                        cv2.LINE_AA,
                    )
                    detail_text = cur_err if cur_err else f"Backend: {backend_label} | URL: {rtsp_url}"
                    cv2.putText(
                        right_panel,
                        detail_text[: settings.STOPWATCH_BAR_MARGIN_X_PX * 2],
                        (
                            settings.STOPWATCH_BAR_MARGIN_X_PX,
                            (h // 2) + settings.STOPWATCH_STATUS1_OFFSET_Y_PX,
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        settings.STOPWATCH_FOOTER_FONT_SCALE,
                        settings.COLOR_HUD_TEXT_BGR,
                        1,
                        cv2.LINE_AA,
                    )

                combined = np.hstack((left_panel, right_panel))
                if display_hook is not None:
                    key = int(display_hook(combined, iteration)) & settings.STOPWATCH_KEY_MASK
                else:
                    cv2.imshow(title, combined)
                    key = cv2.waitKey(settings.STOPWATCH_REFRESH_WAIT_MS) & settings.STOPWATCH_KEY_MASK
                    # Respect manual window close (X button) only after window is visible
                    if iteration > 1 and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1.0:
                        break
                if key in (ord("q"), ord("Q"), settings.STOPWATCH_ESC_KEY_CODE):
                    break
        except Exception as exc:
            print(f"[Stopwatch] Display/stream error: {exc}")
        finally:
            if owns_grabber:
                active_grabber.stop()
            if display_hook is None:
                cv2.destroyAllWindows()

        if not prompt_for_latency:
            return profile.real_car_latency_ms

        raw_ms = input(
            f"Enter measured glass-to-glass latency in ms "
            f"(press Enter to keep {profile.real_car_latency_ms:.1f} ms): "
        ).strip()
        measured_ms = profile.real_car_latency_ms
        if raw_ms:
            try:
                parsed = float(raw_ms)
                measured_ms = round(
                    max(
                        settings.MIN_SYSTEM_LATENCY_MS,
                        min(settings.MAX_SYSTEM_LATENCY_MS, parsed),
                    ),
                    1,
                )
            except ValueError:
                print(f"Invalid number '{raw_ms}'; keeping {measured_ms:.1f} ms.")

        if not dry_run:
            updated = TunableProfile.from_dict(
                {**profile.to_dict(), "real_car_latency_ms": measured_ms}
            )
            ProfileManager.save(updated, self._profile_path)
            print(f"[Stopwatch] Saved real_car_latency_ms = {measured_ms:.1f} ms to {self._profile_path}")
        return measured_ms


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for scripts/track_setup.py.

    input: none
    output: configured argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(
        description="Field calibration wizard for horizon ROI cutoff and live RC hardware."
    )
    parser.add_argument(
        "--horizon",
        action="store_true",
        help="Estimate optimal horizon cutoff row y from videos in data/ and save to profile JSON.",
    )
    parser.add_argument(
        "--hardware",
        action="store_true",
        help="Run interactive live RC car motor floor, steering trim/max-lock, and RTSP latency calibration.",
    )
    parser.add_argument(
        "--stopwatch",
        action="store_true",
        help="Open side-by-side millisecond stopwatch and live RTSP feed to measure glass-to-glass latency.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=settings.DATA_DIR,
        help="Directory containing recorded FPV videos for --horizon calibration.",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=settings.DEFAULT_PROFILE_PATH,
        help="Target profile JSON path (default: config/default_profile.json).",
    )
    parser.add_argument(
        "--rtsp-url",
        type=str,
        default=settings.DEFAULT_RTSP_URL,
        help="Live RC car RTSP stream URL for --hardware latency probe.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print calibrated horizon metrics without modifying profile JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run requested horizon and/or live hardware field calibration steps.

    input: argv (Optional[Sequence[str]]) CLI argument list
    output: exit status code (0 on success, 1 on error)
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.horizon and not args.hardware and not args.stopwatch:
        parser.print_help()
        return 0

    wizard = TrackSetupWizard(profile_path=args.profile, data_dir=args.data_dir)
    if args.horizon:
        wizard.run_horizon_calibration(dry_run=bool(args.dry_run))
    if args.hardware:
        wizard.run_hardware_calibration(rtsp_url=args.rtsp_url)
    if args.stopwatch:
        wizard.run_stopwatch_calibration(rtsp_url=args.rtsp_url, dry_run=bool(args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
