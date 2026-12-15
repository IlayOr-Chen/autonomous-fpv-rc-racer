"""Unit and closed-loop autonomous lap tests for the multi-theme FPV simulator.

Description:
    Verifies racing track geometry, Ackermann/bicycle kinematics, 60-second
    race timer, off-track detection, ``SimCarInterface`` compliance, and full
    autonomous lap completion (< 60s, 0 off-track violations, exact auto
    polarity detection) across ALL 3 simulator track color themes.
"""

import pytest

from src.config import ProfileManager, TunableProfile, settings
from src.control import AutopilotController
from src.gui.widgets import compute_master_scaled_speeds
from src.hardware import CarInterface
from src.simulation import (
    CarKinematics,
    RacingTrack,
    SimCarInterface,
    get_theme,
)
from src.vision import ColorAgnosticVisionPipeline


class TestRacingTrackAndKinematics:
    """Verifies metric track geometry, CTE projection, and Ackermann dynamics.

    Description:
        Validates track closedness, off-track thresholds, steering sign
        conventions, and emergency braking behavior.
    """

    def test_track_start_pose_is_centered_and_on_track(self) -> None:
        """Verify canonical starting pose has near-zero CTE and is strictly on track.

        Description:
            Checks that ``get_start_pose`` places the car dead-center on the
            opening straightaway and that a large lateral offset triggers
            ``is_off_track=True``.

        Args:
            None.

        Returns:
            None.
        """
        track = RacingTrack()
        assert track.total_length_m > 12.0
        sx, sy, _ = track.get_start_pose()

        start_q = track.query_pose(sx, sy)
        assert abs(start_q.cross_track_error_m) < 0.02
        assert start_q.is_off_track is False

        far_q = track.query_pose(sx, sy + settings.SIM_TRACK_LANE_WIDTH_M * 1.5)
        assert far_q.is_off_track is True

    def test_kinematics_steering_directions_timer_and_emergency_stop(self) -> None:
        """Verify wheel > 50% turns right, wheel < 50% turns left, and timer counts down.

        Description:
            Integrates bicycle kinematics under straight, right-turn, and
            left-turn commands and verifies immediate velocity arrest on stop.

        Args:
            None.

        Returns:
            None.
        """
        track = RacingTrack()
        kin = CarKinematics(track)
        _, _, initial_yaw = track.get_start_pose()

        # Right turn (wheel > 50%) increases yaw in y-down world coordinates
        for _ in range(15):
            state_r = kin.step(
                wheel_pct=85.0,
                speed_pct=60.0,
                dt=settings.SIM_DT_SEC,
                theme_name=settings.SIM_THEME_WHITE_MAT,
            )
        assert state_r.yaw_rad > initial_yaw + 0.05
        assert state_r.speed_mps > 0.3
        assert state_r.remaining_time_sec < settings.RACE_DURATION_SEC

        # Reset and verify left turn (wheel < 50%) decreases yaw
        kin.reset()
        for _ in range(15):
            state_l = kin.step(
                wheel_pct=15.0,
                speed_pct=60.0,
                dt=settings.SIM_DT_SEC,
                theme_name=settings.SIM_THEME_WHITE_MAT,
            )
        assert state_l.yaw_rad < initial_yaw - 0.05

        # Immediate emergency stop zeros speed and steering angle
        kin.immediate_stop()
        stopped = kin.snapshot(theme_name=settings.SIM_THEME_WHITE_MAT)
        assert stopped.speed_mps == pytest.approx(0.0)
        assert stopped.steer_rad == pytest.approx(0.0)


class TestSimCarInterfaceAndAutonomousLaps:
    """Verifies SimCarInterface contract and multi-theme autonomous lap completion.

    Description:
        Proves the exact same Vision + PID Control pipeline drives the
        simulated car for >= 1 full lap in < 60 seconds with ZERO off-track
        violations across White Mat, Dark Asphalt, and High-Contrast Gray.
    """

    def test_sim_interface_contract_and_theme_switching(self) -> None:
        """Verify SimCarInterface implements CarInterface and switches themes cleanly.

        Description:
            Validates context-manager lifecycle, FPV/mini-map dimensions,
            dynamic theme switching, and invalid theme rejection.

        Args:
            None.

        Returns:
            None.
        """
        sim = SimCarInterface(theme_name=settings.SIM_THEME_WHITE_MAT)
        assert isinstance(sim, CarInterface)
        with sim:
            assert sim.is_connected is True
            sim.send_control(62.0, 55.0)
            assert sim.get_last_command() == (62.0, 55.0)
            snap = sim.step()
            assert snap.fpv_frame.shape == (
                settings.SIM_FPV_HEIGHT,
                settings.SIM_FPV_WIDTH,
                3,
            )
            assert snap.minimap_frame.shape == (
                settings.SIM_MINIMAP_SIZE_PX,
                settings.SIM_MINIMAP_SIZE_PX,
                3,
            )

            sim.set_theme(settings.SIM_THEME_DARK_ASPHALT)
            assert sim.theme.name == settings.SIM_THEME_DARK_ASPHALT

        assert sim.is_connected is False
        with pytest.raises(ValueError, match="Unknown track theme"):
            get_theme("Neon Rainbow")

    @pytest.mark.parametrize("theme_name", settings.SIM_AVAILABLE_THEMES)
    def test_autonomous_completes_full_lap_under_60s_zero_off_track(
        self,
        theme_name: str,
    ) -> None:
        """Verify autonomous control loop completes >= 1 lap < 60s with 0 off-track on each theme.

        Description:
            Runs the exact ``ColorAgnosticVisionPipeline`` and
            ``AutopilotController`` in closed loop against ``SimCarInterface``
            for the parametrized track theme until 1 full lap completes (bounded
            by 60 simulated seconds), asserting zero off-track violations and
            accurate automatic polarity detection.

        Args:
            theme_name (str): Simulator track theme identifier.

        Returns:
            None.
        """
        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        sim = SimCarInterface(theme_name=theme_name)
        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        autopilot = AutopilotController(
            profile=profile,
            initial_mode=settings.MODE_AUTONOMOUS,
        )

        dt = settings.SIM_DT_SEC
        max_steps = int(round(settings.RACE_DURATION_SEC / dt))
        polarities = []

        with sim:
            snap = sim.reset()
            for _ in range(max_steps):
                vision = pipeline.process(snap.fpv_frame)
                polarities.append(vision.detected_polarity)
                cmd = autopilot.compute_command(vision=vision, dt=dt)
                autopilot.apply_to_car(sim, cmd)
                snap = sim.step(dt=dt)

                assert snap.state.off_track_violations == 0, (
                    f"Off-track violation on theme '{theme_name}' at "
                    f"t={snap.state.elapsed_time_sec:.2f}s, "
                    f"CTE={snap.state.cross_track_error_m:.3f}m"
                )
                if snap.state.laps_completed >= 1:
                    break

        dominant_polarity = max(set(polarities), key=polarities.count)
        assert dominant_polarity == sim.theme.expected_polarity
        assert snap.state.laps_completed >= 1
        assert snap.state.elapsed_time_sec < settings.RACE_DURATION_SEC
        assert snap.state.off_track_violations == 0

    def test_off_track_car_recovers_via_reverse_and_resumes_normal_drive(self) -> None:
        """Verify placing simulated car off-track triggers RECOVERY_REVERSE and re-enters lane.

        Description:
            Places the simulated RC car outside the right lane boundary angled
            away from the track, executes closed-loop Vision + Autopilot ticks,
            and verifies the state machine transitions ``RECOVERY_REVERSE`` ->
            ``REACQUIRE`` -> returns back on-track (``is_off_track == False``)
            and resumes ``NORMAL_DRIVE``.

        Args:
            None.

        Returns:
            None.
        """
        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        sim = SimCarInterface(theme_name=settings.SIM_THEME_WHITE_MAT)
        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        autopilot = AutopilotController(
            profile=profile,
            initial_mode=settings.MODE_AUTONOMOUS,
            auto_recovery_enabled=True,
        )

        sx, sy, syaw = sim.track.get_start_pose()
        off_y = sy + settings.SIM_TRACK_LANE_WIDTH_M * settings.SIM_RECOVERY_TEST_OFFSET_RATIO

        saw_reverse = False
        saw_reacquire = False
        reentered_track = False
        resumed_normal = False

        with sim:
            snap = sim.set_pose(
                sx + settings.SIM_RECOVERY_TEST_START_X_M,
                off_y,
                syaw + settings.SIM_RECOVERY_TEST_YAW_RAD,
            )
            assert snap.state.is_off_track is True

            for _ in range(settings.SIM_RECOVERY_TEST_MAX_STEPS):
                vision = pipeline.process(snap.fpv_frame)
                cmd = autopilot.compute_command(
                    vision=vision,
                    dt=settings.SIM_DT_SEC,
                    is_off_track=snap.state.is_off_track,
                    off_track_side=snap.state.cross_track_error_m,
                )
                if cmd.drive_state == settings.DRIVE_STATE_RECOVERY_REVERSE and cmd.speed_pct < 0.0:
                    saw_reverse = True
                if cmd.drive_state == settings.DRIVE_STATE_REACQUIRE:
                    saw_reacquire = True
                autopilot.apply_to_car(sim, cmd)
                snap = sim.step(dt=settings.SIM_DT_SEC)
                if saw_reverse and not snap.state.is_off_track:
                    reentered_track = True
                if reentered_track and cmd.drive_state == settings.DRIVE_STATE_NORMAL:
                    resumed_normal = True
                    break

        assert saw_reverse is True
        assert saw_reacquire is True
        assert reentered_track is True
        assert resumed_normal is True

    @pytest.mark.parametrize(
        "theme_name",
        [settings.SIM_THEME_WHITE_MAT, settings.SIM_THEME_DARK_ASPHALT],
    )
    @pytest.mark.parametrize("border_sign", [-1.0, 1.0], ids=["left_border", "right_border"])
    def test_border_positioned_car_returns_to_dashed_center_without_riding_border(
        self,
        theme_name: str,
        border_sign: float,
    ) -> None:
        """Verify car placed directly on left or right solid border pulls back to center.

        Description:
            Positions the simulated RC car directly atop either the left or
            right solid outer road border on both White Mat and Dark Asphalt,
            engages Autonomous mode, and asserts the car immediately steers
            inward back onto the dashed center line without riding the edge or
            leaving the track.

        Args:
            theme_name (str): Simulator track theme identifier.
            border_sign (float): ``-1.0`` for left border, ``+1.0`` for right border.

        Returns:
            None.
        """
        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        sim = SimCarInterface(theme_name=theme_name)
        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        autopilot = AutopilotController(
            profile=profile,
            initial_mode=settings.MODE_AUTONOMOUS,
            auto_recovery_enabled=True,
        )

        sx, sy, syaw = sim.track.get_start_pose()
        border_y = sy + border_sign * settings.SIM_TRACK_LANE_WIDTH_M * settings.SIM_BORDER_RIDE_OFFSET_RATIO

        with sim:
            snap = sim.set_pose(sx + 1.2, border_y, syaw)
            assert abs(snap.state.cross_track_error_m) > 0.38
            ctes = []
            for _ in range(settings.SIM_BORDER_RECOVERY_STEPS):
                vision = pipeline.process(snap.fpv_frame)
                cmd = autopilot.compute_command(
                    vision=vision,
                    dt=settings.SIM_DT_SEC,
                    is_off_track=snap.state.is_off_track,
                    off_track_side=snap.state.cross_track_error_m,
                )
                autopilot.apply_to_car(sim, cmd)
                snap = sim.step(dt=settings.SIM_DT_SEC)
                ctes.append(snap.state.cross_track_error_m)

        final_mean_cte = abs(sum(ctes[-20:]) / 20.0)
        assert final_mean_cte < 0.16
        assert snap.state.off_track_violations == 0

    @pytest.mark.parametrize("exit_side", [-1.0, 1.0], ids=["left_off_track", "right_off_track"])
    def test_brisk_counter_steer_reverse_recovery_from_both_sides(
        self,
        exit_side: float,
    ) -> None:
        """Verify fast counter-steer reverse recovery works from BOTH left and right exits.

        Description:
            Places the simulated RC car off-track on either the left or right
            side angled outward, confirms ``RECOVERY_REVERSE`` achieves brisk
            reverse speed (``speed_mps < -0.6 m/s``) while counter-steering in
            the exact direction that swings the nose back onto the dashed center
            line, and transitions cleanly back to ``NORMAL_DRIVE`` on-track.

        Args:
            exit_side (float): ``-1.0`` for left off-track exit, ``+1.0`` for right.

        Returns:
            None.
        """
        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        sim = SimCarInterface(theme_name=settings.SIM_THEME_WHITE_MAT)
        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        autopilot = AutopilotController(
            profile=profile,
            initial_mode=settings.MODE_AUTONOMOUS,
            auto_recovery_enabled=True,
        )

        sx, sy, syaw = sim.track.get_start_pose()
        off_y = sy + exit_side * settings.SIM_TRACK_LANE_WIDTH_M * settings.SIM_RECOVERY_TEST_OFFSET_RATIO
        yaw_tilt = exit_side * settings.SIM_RECOVERY_TEST_YAW_RAD

        min_reverse_mps = 0.0
        saw_correct_counter_steer = False
        reentered_track = False
        resumed_normal = False

        with sim:
            snap = sim.set_pose(
                sx + settings.SIM_RECOVERY_TEST_START_X_M,
                off_y,
                syaw + yaw_tilt,
            )
            assert snap.state.is_off_track is True

            for _ in range(settings.SIM_RECOVERY_TEST_MAX_STEPS):
                vision = pipeline.process(snap.fpv_frame)
                cmd = autopilot.compute_command(
                    vision=vision,
                    dt=settings.SIM_DT_SEC,
                    is_off_track=snap.state.is_off_track,
                    off_track_side=snap.state.cross_track_error_m,
                    current_speed_mps=snap.state.speed_mps,
                )
                if cmd.drive_state == settings.DRIVE_STATE_RECOVERY_REVERSE:
                    assert cmd.corner_phase == settings.CORNER_PHASE_REVERSE_RECOVERY
                    if exit_side > 0.0 and cmd.wheel_pct > settings.WHEEL_PERCENT_CENTER + 20.0:
                        saw_correct_counter_steer = True
                    if exit_side < 0.0 and cmd.wheel_pct < settings.WHEEL_PERCENT_CENTER - 20.0:
                        saw_correct_counter_steer = True
                autopilot.apply_to_car(sim, cmd)
                snap = sim.step(dt=settings.SIM_DT_SEC)
                min_reverse_mps = min(min_reverse_mps, snap.state.speed_mps)

                if min_reverse_mps < -0.5 and not snap.state.is_off_track:
                    reentered_track = True
                if reentered_track and cmd.drive_state == settings.DRIVE_STATE_NORMAL:
                    resumed_normal = True
                    break

        assert min_reverse_mps < -0.6
        assert saw_correct_counter_steer is True
        assert reentered_track is True
        assert resumed_normal is True

    def test_turbo_master_speed_preset_completes_lap_zero_off_track(self) -> None:
        """Verify Turbo (100%) Master Speed preset completes a fast lap with 0 off-track.

        Description:
            Configures the Hybrid Stanley + Pure Pursuit + Slow-In/Fast-Out
            stack at the maximum ``Turbo (100%)`` Master Speed preset and proves
            the car never understeers off-track through any 90-degree turn or
            hairpin while completing a full lap rapidly.

        Args:
            None.

        Returns:
            None.
        """
        cruise, max_straight, min_curve = compute_master_scaled_speeds(100)
        profile = TunableProfile(
            target_cruise_speed_pct=cruise,
            max_straight_speed_pct=max_straight,
            min_curve_speed_pct=min_curve,
        )
        sim = SimCarInterface(theme_name=settings.SIM_THEME_WHITE_MAT)
        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        autopilot = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)

        dt = settings.SIM_DT_SEC
        max_steps = int(round(30.0 / dt))
        seen_phases = set()
        with sim:
            snap = sim.reset()
            for _ in range(max_steps):
                vision = pipeline.process(snap.fpv_frame)
                cmd = autopilot.compute_command(
                    vision=vision,
                    dt=dt,
                    is_off_track=snap.state.is_off_track,
                    off_track_side=snap.state.cross_track_error_m,
                    current_speed_mps=snap.state.speed_mps,
                )
                seen_phases.add(cmd.corner_phase)
                autopilot.apply_to_car(sim, cmd)
                snap = sim.step(dt=dt)
                assert snap.state.off_track_violations == 0
                if snap.state.laps_completed >= 1:
                    break

        assert snap.state.laps_completed >= 1
        assert snap.state.elapsed_time_sec < 20.0
        assert settings.CORNER_PHASE_STRAIGHT in seen_phases
        assert settings.CORNER_PHASE_BRAKE_ENTRY in seen_phases
        assert settings.CORNER_PHASE_APEX_ACCEL in seen_phases

    def test_sim_to_real_170ms_latency_and_sensor_noise_completes_lap_zero_off_track(self) -> None:
        """Verify autonomous driving completes >=1 lap with 0 off-track under 170ms latency and camera noise.

        input: none
        output: None
        """
        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        sim = SimCarInterface(
            theme_name=settings.SIM_THEME_WHITE_MAT,
            realistic_mode=True,
        )
        assert sim.realistic_mode is True
        assert sim.latency_ms == pytest.approx(settings.SIM_REALISTIC_LATENCY_MS)

        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        autopilot = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)
        autopilot.latency_compensator.set_latency_ms(sim.latency_ms)

        dt = settings.SIM_DT_SEC
        max_steps = int(round(35.0 / dt))
        with sim:
            snap = sim.reset()
            for _ in range(max_steps):
                vision = pipeline.process(snap.fpv_frame)
                cmd = autopilot.compute_command(
                    vision=vision,
                    dt=dt,
                    is_off_track=snap.state.is_off_track,
                    off_track_side=snap.state.cross_track_error_m,
                    current_speed_mps=snap.state.speed_mps,
                )
                autopilot.apply_to_car(sim, cmd)
                snap = sim.step(dt=dt)
                assert snap.state.off_track_violations == 0
                if snap.state.laps_completed >= 1:
                    break

        assert snap.state.laps_completed >= 1
        assert snap.state.off_track_violations == 0

    def test_pink_track_4_real_mini_rc_digital_twin_geometry_and_closed_loop_lap(self) -> None:
        """Verify Pink Track #4 (Real Mini-RC) uses 4cm wheelbase/11cm lane/170ms latency and completes a full lap.

        input: none
        output: None
        """
        from src.gui.widgets.tuning_panel import compute_real_master_scaled_speeds

        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        c, mx, mn, cap = compute_real_master_scaled_speeds(45.0)
        profile.real_target_cruise_speed_pct = c
        profile.real_max_straight_speed_pct = mx
        profile.real_min_curve_speed_pct = mn
        profile.real_max_safe_corner_speed_pct = cap

        sim = SimCarInterface(theme_name=settings.SIM_THEME_PINK_MINI_RC)
        assert sim.real_mini_rc_mode is True
        assert sim.latency_ms == pytest.approx(settings.SIM_REALISTIC_LATENCY_MS)
        assert sim.track.lane_width_m == pytest.approx(settings.SIM_REAL_TRACK_LANE_WIDTH_M)
        assert 3.8 <= sim.track.total_length_m <= 5.2

        # Dynamic theme switch back to standard White Mat restores standard scale cleanly
        sim.set_theme(settings.SIM_THEME_WHITE_MAT)
        assert sim.real_mini_rc_mode is False
        assert sim.track.lane_width_m == pytest.approx(settings.SIM_TRACK_LANE_WIDTH_M)
        sim.set_theme(settings.SIM_THEME_PINK_MINI_RC)
        assert sim.real_mini_rc_mode is True

        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        pipeline.configure_source_roi(is_live_rc=True)
        autopilot = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)
        autopilot.configure_source_latency(is_live_rc=True)

        dt = settings.SIM_DT_SEC
        max_steps = int(round(settings.RACE_DURATION_SEC / dt))
        ctes = []
        with sim:
            snap = sim.reset()
            for _ in range(max_steps):
                vision = pipeline.process(snap.fpv_frame)
                cmd = autopilot.compute_command(vision=vision, dt=dt)
                autopilot.apply_to_car(sim, cmd)
                snap = sim.step(dt=dt)
                ctes.append(abs(snap.state.cross_track_error_m))
                if snap.state.laps_completed >= 1:
                    break

        assert snap.state.laps_completed >= 1
        assert snap.state.best_lap_time_sec is not None
        assert snap.state.best_lap_time_sec < 35.0
        assert (sum(ctes) / max(1, len(ctes))) < 0.045

    def test_f1_grand_prix_circuit_completes_fast_lap_zero_off_track_and_renders_broadcast_hud(
        self,
    ) -> None:
        """Verify F1 Grand Prix theme completes >= 1 fast lap with 0 off-track and renders F1 broadcast HUD.

        input: self
        output: None
        """
        from src.simulation import FPVSimulatorRenderer
        import numpy as np

        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        sim = SimCarInterface(theme_name=settings.SIM_THEME_F1_GRAND_PRIX)
        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        pipeline.configure_source_roi(is_live_rc=False)
        autopilot = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)
        autopilot.configure_source_latency(is_live_rc=False)

        dt = settings.SIM_DT_SEC
        max_steps = int(round(25.0 / dt))
        with sim:
            snap = sim.reset()
            for _ in range(max_steps):
                vision = pipeline.process(snap.fpv_frame, dt=dt)
                cmd = autopilot.compute_command(
                    vision=vision,
                    dt=dt,
                    is_off_track=snap.state.is_off_track,
                    off_track_side=snap.state.cross_track_error_m,
                    current_speed_mps=snap.state.speed_mps,
                )
                autopilot.apply_to_car(sim, cmd)
                snap = sim.step(dt=dt)
                if snap.state.laps_completed >= 1:
                    break

        assert snap.state.laps_completed >= 1
        assert snap.state.off_track_violations == 0
        assert snap.state.best_lap_time_sec is not None
        assert snap.state.best_lap_time_sec < 15.0

        # Broadcast HUD renders cleanly onto bottom-center pod without raising
        hud_canvas = snap.fpv_frame.copy()
        out = FPVSimulatorRenderer.render_f1_broadcast_hud(
            canvas=hud_canvas,
            state=snap.state,
            wheel_pct=50.0,
            speed_pct=92.0,
        )
        assert out.shape == snap.fpv_frame.shape
        assert not np.array_equal(out[-60:, 240:400], snap.fpv_frame[-60:, 240:400])

