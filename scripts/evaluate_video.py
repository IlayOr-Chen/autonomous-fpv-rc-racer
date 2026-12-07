"""Headless real-video evaluation script for local FPV recordings in ``data/``.

Description:
    Processes every video in ``data/`` (or a specified video path) through the
    exact ``ColorAgnosticVisionPipeline`` and ``TeslaOverlayRenderer``, exports
    annotated diagnostic frames (straights and sharp hairpins) into
    ``tmp_debug/eval/``, and prints a quantitative benchmark table covering
    detection rate %, steering stability, latency (ms), and throughput (FPS).
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Allow running directly via `python scripts/evaluate_video.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ProfileManager, TunableProfile, settings
from src.hardware import VideoFilePlayer
from src.vision import ColorAgnosticVisionPipeline, TeslaOverlayRenderer, VisionResult


@dataclass(frozen=True)
class VideoEvaluationReport:
    """Aggregated quantitative metrics from evaluating one real FPV video.

    Description:
        Summarizes per-video frame counts, lane detection reliability, steering
        smoothness, latency, and throughput for benchmark tables.

    Args:
        video_name (str): Filename of the evaluated video.
        total_frames (int): Number of frames processed.
        resolution (str): ``WxH`` resolution string.
        direct_detection_rate_pct (float): Percentage of frames with direct lock.
        effective_tracking_rate_pct (float): Percentage with direct lock OR turn memory.
        mean_latency_ms (float): Average vision processing time in milliseconds.
        avg_fps (float): Effective processing throughput in FPS.
        steering_stability_delta_pct (float): Mean frame-to-frame |delta wheel %|.
        saved_frames (int): Number of diagnostic frames written to ``tmp_debug/``.
    """

    video_name: str
    total_frames: int
    resolution: str
    direct_detection_rate_pct: float
    effective_tracking_rate_pct: float
    mean_latency_ms: float
    avg_fps: float
    steering_stability_delta_pct: float
    saved_frames: int


def estimate_preview_controls(
    vision: VisionResult,
    profile: TunableProfile,
) -> Tuple[float, float]:
    """Compute preview Wheel (0-100%) and Speed (0-100%) commands from VisionResult.

    Description:
        Uses the full ``AutopilotController`` when available, or a matching
        proportional + curvature feedforward estimate during standalone vision
        evaluation so HUD readouts and stability metrics remain consistent.

    Args:
        vision (VisionResult): Vision pipeline output for the current frame.
        profile (TunableProfile): Active tuning profile gains and speed bounds.

    Returns:
        Tuple[float, float]: ``(wheel_pct, speed_pct)`` clamped to [0.0, 100.0].
    """
    steer_offset = (
        profile.pid_kp * vision.slope.lateral_error
        + profile.curvature_ff_gain * vision.slope.curvature
    )
    wheel_pct = float(
        np.clip(
            settings.WHEEL_PERCENT_CENTER + steer_offset,
            settings.WHEEL_PERCENT_MIN,
            settings.WHEEL_PERCENT_MAX,
        )
    )
    demand = min(
        1.0,
        settings.SPEED_ERROR_WEIGHT * abs(vision.slope.lateral_error)
        + settings.SPEED_CURVATURE_WEIGHT * abs(vision.slope.curvature),
    )
    speed_span = profile.max_straight_speed_pct - profile.min_curve_speed_pct
    speed_pct = profile.max_straight_speed_pct - demand * speed_span
    if not vision.tracking.detected:
        speed_pct *= settings.LOW_CONFIDENCE_SPEED_FACTOR
    speed_pct = float(
        np.clip(
            speed_pct,
            settings.SPEED_PERCENT_MIN,
            settings.SPEED_PERCENT_MAX,
        )
    )
    return (wheel_pct, speed_pct)


def evaluate_single_video(
    video_path: Path,
    profile: TunableProfile,
    output_dir: Path,
    samples_per_video: int = 6,
) -> VideoEvaluationReport:
    """Evaluate one local FPV video headlessly and export diagnostic frames.

    Description:
        Runs every frame through ``ColorAgnosticVisionPipeline``, records
        detection rate, latency, FPS, and steering stability, and saves evenly
        spaced plus peak-curvature hairpin overlay snapshots to ``output_dir``.

    Args:
        video_path (Path): Path to the input video file.
        profile (TunableProfile): Active vision and speed parameters.
        output_dir (Path): Directory where diagnostic overlay JPEGs are saved.
        samples_per_video (int): Number of evenly spaced snapshots to export.

    Returns:
        VideoEvaluationReport: Quantitative metrics for the video.
    """
    player = VideoFilePlayer(video_path, loop=False)
    if not player.open():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    pipeline = ColorAgnosticVisionPipeline(profile=profile)
    renderer = TeslaOverlayRenderer()
    output_dir.mkdir(parents=True, exist_ok=True)

    total_est = max(1, player.total_frames)
    sample_indices = {
        max(1, int(round(total_est * frac)))
        for frac in np.linspace(0.08, 0.92, num=max(1, samples_per_video))
    }

    latencies_ms: List[float] = []
    wheel_history: List[float] = []
    direct_locks = 0
    effective_locks = 0
    frame_count = 0
    saved_frames = 0
    resolution = "unknown"

    peak_curve_abs = -1.0
    peak_curve_overlay: Optional[np.ndarray] = None
    peak_curve_idx = 0

    try:
        while True:
            pkt = player.next_frame()
            if pkt is None:
                break
            frame_count += 1
            if frame_count == 1:
                h, w = pkt.frame.shape[:2]
                resolution = f"{w}x{h}"

            vision = pipeline.process(pkt.frame)
            latencies_ms.append(vision.processing_ms)

            if vision.tracking.detected:
                direct_locks += 1
                effective_locks += 1
            elif vision.tracking.using_turn_memory:
                effective_locks += 1

            wheel_pct, speed_pct = estimate_preview_controls(vision, profile)
            wheel_history.append(wheel_pct)
            inst_fps = 1000.0 / max(0.1, vision.processing_ms)

            need_save = frame_count in sample_indices
            curve_abs = abs(vision.slope.curvature)
            is_new_peak = vision.tracking.detected and curve_abs > peak_curve_abs

            if need_save or is_new_peak:
                overlay = renderer.render(
                    frame_bgr=pkt.frame,
                    vision=vision,
                    wheel_pct=wheel_pct,
                    speed_pct=speed_pct,
                    fps=inst_fps,
                    mode=settings.MODE_AUTONOMOUS,
                    show_horizon=True,
                    show_debug_mask=True,
                )
                if need_save:
                    out_path = output_dir / f"{video_path.stem}_f{frame_count:04d}.jpg"
                    cv2.imwrite(str(out_path), overlay)
                    saved_frames += 1
                if is_new_peak:
                    peak_curve_abs = curve_abs
                    peak_curve_overlay = overlay
                    peak_curve_idx = frame_count
    finally:
        player.close()

    if peak_curve_overlay is not None:
        peak_path = output_dir / f"{video_path.stem}_peak_curve_f{peak_curve_idx:04d}.jpg"
        cv2.imwrite(str(peak_path), peak_curve_overlay)
        saved_frames += 1

    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    avg_fps = (1000.0 / mean_lat) if mean_lat > 0.0 else 0.0
    if len(wheel_history) >= 2:
        stability = float(np.mean(np.abs(np.diff(np.array(wheel_history, dtype=np.float64)))))
    else:
        stability = 0.0

    denom = float(max(1, frame_count))
    return VideoEvaluationReport(
        video_name=video_path.name,
        total_frames=frame_count,
        resolution=resolution,
        direct_detection_rate_pct=100.0 * float(direct_locks) / denom,
        effective_tracking_rate_pct=100.0 * float(effective_locks) / denom,
        mean_latency_ms=mean_lat,
        avg_fps=avg_fps,
        steering_stability_delta_pct=stability,
        saved_frames=saved_frames,
    )


def discover_videos(target: Optional[Path]) -> List[Path]:
    """Find all supported video files in ``data/`` or validate a specific path.

    Description:
        Scans ``settings.DATA_DIR`` when no explicit path is provided.

    Args:
        target (Optional[Path]): Optional single video file or directory path.

    Returns:
        List[Path]: Sorted list of video file paths to evaluate.
    """
    if target is not None:
        if target.is_file():
            return [target]
        search_dir = target
    else:
        search_dir = settings.DATA_DIR

    if not search_dir.exists():
        return []

    videos = [
        p
        for p in sorted(search_dir.iterdir())
        if p.is_file() and p.suffix.lower() in settings.SUPPORTED_VIDEO_EXTENSIONS
    ]
    return videos


def main() -> int:
    """CLI entry point for headless real-video evaluation.

    Description:
        Parses optional CLI arguments, runs evaluation on all discovered FPV
        videos, prints a formatted Markdown-compatible metrics table, and exits
        with code 0 on success.

    Args:
        None.

    Returns:
        int: Process exit code (0 on success, 1 if no videos found).
    """
    parser = argparse.ArgumentParser(
        description="Evaluate color-agnostic vision pipeline on real FPV videos in data/."
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help="Optional path to a specific video file or directory (default: data/).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=6,
        help="Number of evenly spaced diagnostic frames to export per video.",
    )
    args = parser.parse_args()

    profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
    videos = discover_videos(args.path)
    if not videos:
        print(f"No video files found in {args.path or settings.DATA_DIR}.")
        return 1

    output_dir = settings.TMP_DEBUG_DIR / "eval"
    print(f"Evaluating {len(videos)} video(s) -> diagnostic overlays in {output_dir}\n")
    print(
        f"{'Video':<12} {'Frames':>6} {'Res':>10} {'Direct%':>9} "
        f"{'Track%':>8} {'Lat(ms)':>9} {'FPS':>7} {'Steer d%':>9} {'Saved':>6}"
    )
    print("-" * 86)

    for vid in videos:
        report = evaluate_single_video(
            video_path=vid,
            profile=profile,
            output_dir=output_dir,
            samples_per_video=args.samples,
        )
        print(
            f"{report.video_name:<12} {report.total_frames:>6d} {report.resolution:>10} "
            f"{report.direct_detection_rate_pct:>8.1f}% {report.effective_tracking_rate_pct:>7.1f}% "
            f"{report.mean_latency_ms:>8.2f} {report.avg_fps:>7.1f} "
            f"{report.steering_stability_delta_pct:>8.2f}% {report.saved_frames:>6d}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
