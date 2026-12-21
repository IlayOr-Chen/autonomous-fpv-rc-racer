"""Headless autonomous lap verification across all simulator track color themes.

Description:
    Runs a full 60-second autonomous race using the exact same
    ``ColorAgnosticVisionPipeline`` and ``AutopilotController`` across all
    three simulator themes (White Mat / Black Lines, Dark Asphalt / White
    Lines, and High-Contrast Gray). Programmatically verifies:
      1. Automatic polarity detection matches each theme's ground truth.
      2. >= 1 full lap completed within 60 seconds.
      3. ZERO off-track violations across the entire 60-second race.
    Saves diagnostic overlay + mini-map snapshots to ``tmp_debug/sim/``.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ProfileManager, TunableProfile, settings
from src.control import AutopilotController
from src.simulation import SimCarInterface
from src.vision import ColorAgnosticVisionPipeline, TeslaOverlayRenderer


@dataclass(frozen=True)
class ThemeVerificationReport:
    """Quantitative autonomous 60-second race summary for one simulator theme.

    Description:
        Captures automatic polarity accuracy, lap count, best lap time, mean
        cross-track error, off-track violation count, and effective FPS.

    Args:
        theme_name (str): Simulator track theme name.
        detected_polarity (str): Most frequent polarity resolved by AUTO vision.
        polarity_matched (bool): True if resolved polarity equals theme ground truth.
        laps_completed (int): Total laps completed in 60 seconds.
        best_lap_sec (float): Fastest single lap duration in seconds (0 if none).
        mean_cte_m (float): Mean absolute cross-track error in meters.
        off_track_violations (int): Count of off-track violation events.
        off_track_frames (int): Count of frames outside track borders.
        avg_fps (float): Mean end-to-end simulation + vision + control FPS.
    """

    theme_name: str
    detected_polarity: str
    polarity_matched: bool
    laps_completed: int
    best_lap_sec: float
    mean_cte_m: float
    off_track_violations: int
    off_track_frames: int
    avg_fps: float


def run_theme_race(
    theme_name: str,
    profile: TunableProfile,
    duration_sec: float = settings.RACE_DURATION_SEC,
    save_snapshot: bool = True,
    realistic_mode: bool = False,
) -> ThemeVerificationReport:
    """Run one deterministic headless autonomous race on the requested track theme.

    input: theme_name (str), profile (TunableProfile), duration_sec (float), save_snapshot (bool), realistic_mode (bool)
    output: ThemeVerificationReport with lap, CTE, off-track, polarity, and FPS metrics
    """
    sim = SimCarInterface(theme_name=theme_name, realistic_mode=realistic_mode)
    sim.connect()
    pipeline = ColorAgnosticVisionPipeline(profile=profile)
    autopilot = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)
    if realistic_mode:
        autopilot.latency_compensator.set_latency_ms(sim.latency_ms)
    renderer = TeslaOverlayRenderer()

    dt = settings.SIM_DT_SEC
    total_steps = int(round(duration_sec / dt))
    snap = sim.reset()

    abs_ctes: List[float] = []
    polarities: List[str] = []
    t_start = time.perf_counter()
    snapshot_step = max(1, total_steps // settings.SIM_VERIFY_SNAPSHOT_DIVISOR)
    out_dir = settings.TMP_DEBUG_DIR / "sim"
    if save_snapshot:
        out_dir.mkdir(parents=True, exist_ok=True)

    for step_idx in range(total_steps):
        vision = pipeline.process(snap.fpv_frame)
        polarities.append(vision.detected_polarity)

        cmd = autopilot.compute_command(
            vision=vision,
            dt=dt,
            is_off_track=snap.state.is_off_track,
            off_track_side=snap.state.cross_track_error_m,
            current_speed_mps=snap.state.speed_mps,
        )
        autopilot.apply_to_car(sim, cmd)
        snap = sim.step(dt=dt)
        abs_ctes.append(abs(snap.state.cross_track_error_m))

        if save_snapshot and step_idx == snapshot_step:
            overlay = renderer.render(
                frame_bgr=snap.fpv_frame,
                vision=vision,
                wheel_pct=cmd.wheel_pct,
                speed_pct=cmd.speed_pct,
                fps=settings.MS_PER_SECOND / max(
                    settings.EPSILON_MIN_LATENCY_MS,
                    vision.processing_ms,
                ),
                mode=cmd.mode,
                show_horizon=True,
                show_debug_mask=True,
                drive_state=cmd.drive_state,
                corner_phase=cmd.corner_phase,
            )
            # Paste mini-map into bottom-right corner of diagnostic snapshot
            mm = snap.minimap_frame
            mh, mw = mm.shape[:2]
            pad = settings.SIM_VERIFY_MINIMAP_PAD_PX
            overlay[
                overlay.shape[0] - mh - pad : overlay.shape[0] - pad,
                overlay.shape[1] - mw - pad : overlay.shape[1] - pad,
            ] = mm
            safe_slug = theme_name.lower().replace(" ", "_").replace("/", "_")
            cv2.imwrite(str(out_dir / f"sim_{safe_slug}.jpg"), overlay)

    elapsed_wall = max(settings.EPSILON_SAFE_DIV, time.perf_counter() - t_start)
    sim.disconnect()

    dominant_pol = max(set(polarities), key=polarities.count) if polarities else "UNKNOWN"
    final_state = snap.state
    return ThemeVerificationReport(
        theme_name=theme_name,
        detected_polarity=dominant_pol,
        polarity_matched=(dominant_pol == sim.theme.expected_polarity),
        laps_completed=final_state.laps_completed,
        best_lap_sec=float(final_state.best_lap_time_sec or 0.0),
        mean_cte_m=float(np.mean(abs_ctes)) if abs_ctes else 0.0,
        off_track_violations=final_state.off_track_violations,
        off_track_frames=final_state.off_track_frames,
        avg_fps=float(total_steps) / elapsed_wall,
    )


def verify_off_track_recovery(profile: TunableProfile) -> bool:
    """Verify autonomous off-track recovery (RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE).

    Description:
        Places the simulated car outside the right lane border tilted away from
        the track, steps the closed-loop Vision + Autopilot controller, and
        confirms the car triggers ``RECOVERY_REVERSE``, reverses back onto the
        lane, re-acquires lock, and resumes ``NORMAL_DRIVE`` cleanly on-track.

    Args:
        profile (TunableProfile): Active vision & PID tuning profile.

    Returns:
        bool: True if controlled reverse recovery succeeded cleanly.
    """
    sim = SimCarInterface(theme_name=settings.SIM_THEME_WHITE_MAT)
    sim.connect()
    pipeline = ColorAgnosticVisionPipeline(profile=profile)
    autopilot = AutopilotController(
        profile=profile,
        initial_mode=settings.MODE_AUTONOMOUS,
        auto_recovery_enabled=True,
    )

    sx, sy, syaw = sim.track.get_start_pose()
    off_y = sy + settings.SIM_TRACK_LANE_WIDTH_M * settings.SIM_RECOVERY_TEST_OFFSET_RATIO
    snap = sim.set_pose(sx + settings.SIM_RECOVERY_TEST_START_X_M, off_y, syaw + settings.SIM_RECOVERY_TEST_YAW_RAD)

    saw_reverse = False
    reentered_on_track = False
    resumed_normal = False
    dt = settings.SIM_DT_SEC

    for _ in range(settings.SIM_RECOVERY_TEST_MAX_STEPS):
        vision = pipeline.process(snap.fpv_frame)
        cmd = autopilot.compute_command(
            vision=vision,
            dt=dt,
            is_off_track=snap.state.is_off_track,
            off_track_side=snap.state.cross_track_error_m,
            current_speed_mps=snap.state.speed_mps,
        )
        if cmd.drive_state == settings.DRIVE_STATE_RECOVERY_REVERSE and cmd.speed_pct < 0.0:
            saw_reverse = True
        autopilot.apply_to_car(sim, cmd)
        snap = sim.step(dt=dt)
        if saw_reverse and not snap.state.is_off_track:
            reentered_on_track = True
        if reentered_on_track and cmd.drive_state == settings.DRIVE_STATE_NORMAL:
            resumed_normal = True
            break

    sim.disconnect()
    return saw_reverse and reentered_on_track and resumed_normal


def main() -> int:
    """Verify autonomous 60-second lap completion across all 3 track themes + recovery.

    Description:
        Executes ``run_theme_race`` for every theme in
        ``settings.SIM_AVAILABLE_THEMES``, verifies off-track reverse recovery
        via ``verify_off_track_recovery``, prints a formatted summary table,
        and returns exit code 0 only if every check passes strictly.

    Args:
        None.

    Returns:
        int: 0 when all themes and recovery pass strictly, 1 otherwise.
    """
    profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
    turbo_cruise = settings.MAX_TARGET_CRUISE_SPEED_PCT
    turbo_straight = min(
        settings.SPEED_PERCENT_MAX,
        turbo_cruise * settings.MASTER_SPEED_STRAIGHT_RATIO,
    )
    turbo_curve = max(
        settings.MASTER_SPEED_MIN_CURVE_FLOOR_PCT,
        min(
            settings.MASTER_SPEED_MIN_CURVE_CAP_PCT,
            turbo_cruise * settings.MASTER_SPEED_CURVE_RATIO,
        ),
    )
    turbo_profile = TunableProfile(
        roi_top_ratio=profile.roi_top_ratio,
        polarity_mode=profile.polarity_mode,
        pid_kp=profile.pid_kp,
        pid_ki=profile.pid_ki,
        pid_kd=profile.pid_kd,
        curvature_ff_gain=profile.curvature_ff_gain,
        target_cruise_speed_pct=turbo_cruise,
        max_straight_speed_pct=turbo_straight,
        min_curve_speed_pct=turbo_curve,
        adaptive_c_offset=profile.adaptive_c_offset,
        steering_trim=profile.steering_trim,
        camera_center_offset_pct=profile.camera_center_offset_pct,
        invert_steering=profile.invert_steering,
        system_latency_ms=profile.system_latency_ms,
        steering_max_range=profile.steering_max_range,
    )

    print(
        f"{'Track Theme (Speed Profile)':<36} {'Polarity':<18} {'Laps':>5} "
        f"{'BestLap':>8} {'MeanCTE':>8} {'OffTrk':>7} {'FPS':>7}"
    )
    print("-" * settings.SIM_VERIFY_TABLE_RULE_WIDTH)

    all_passed = True
    speed_modes = (
        ("Default", profile, True, False),
        ("Turbo 100%", turbo_profile, False, False),
    )
    for speed_label, active_prof, save_snap, is_real in speed_modes:
        for theme_name in settings.SIM_AVAILABLE_THEMES:
            rep = run_theme_race(
                theme_name=theme_name,
                profile=active_prof,
                save_snapshot=save_snap,
                realistic_mode=is_real,
            )
            pol_short = (
                "DARK_ON_LIGHT"
                if rep.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
                else "LIGHT_ON_DARK"
            )
            row_label = f"{rep.theme_name} [{speed_label}]"
            print(
                f"{row_label:<36} {pol_short:<18} {rep.laps_completed:>5d} "
                f"{rep.best_lap_sec:>7.2f}s {rep.mean_cte_m:>7.3f}m "
                f"{rep.off_track_violations:>7d} {rep.avg_fps:>7.1f}"
            )
            if not (
                rep.polarity_matched
                and rep.laps_completed >= 1
                and rep.off_track_violations == 0
            ):
                all_passed = False

    # Sim-to-Real 170ms latency + camera noise verification
    real_rep = run_theme_race(
        theme_name=settings.SIM_THEME_WHITE_MAT,
        profile=profile,
        save_snapshot=False,
        realistic_mode=True,
    )
    real_pol = (
        "DARK_ON_LIGHT"
        if real_rep.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
        else "LIGHT_ON_DARK"
    )
    real_label = "White Mat [Sim-to-Real 170ms+Noise]"
    print(
        f"{real_label:<36} {real_pol:<18} {real_rep.laps_completed:>5d} "
        f"{real_rep.best_lap_sec:>7.2f}s {real_rep.mean_cte_m:>7.3f}m "
        f"{real_rep.off_track_violations:>7d} {real_rep.avg_fps:>7.1f}"
    )
    if not (
        real_rep.polarity_matched
        and real_rep.laps_completed >= 1
        and real_rep.off_track_violations == 0
    ):
        all_passed = False

    recovery_ok = verify_off_track_recovery(profile=profile)
    print(f"\nOff-Track Recovery (RECOVERY_REVERSE -> REACQUIRE -> NORMAL_DRIVE): {'PASS' if recovery_ok else 'FAIL'}")

    if all_passed and recovery_ok:
        print(
            f"PASS: Autonomous loop completed >= 1 full lap in <60s with 0 off-track violations "
            f"on ALL {len(settings.SIM_AVAILABLE_THEMES)} themes (Default, Turbo 100%, & Sim-to-Real 170ms+Noise) "
            "+ verified off-track recovery!"
        )
        return 0

    print("FAIL: One or more simulator themes or off-track recovery checks failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
