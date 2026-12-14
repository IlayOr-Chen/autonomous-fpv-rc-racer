"""Headless PyQt6 verification tests for the Tesla Mission Control Dashboard.

Description:
    Exercises ``MissionControlWindow`` offscreen across Simulation (all 3
    themes), Video File playback (Play/Pause/Step/Replay), Manual WASD driving,
    Autonomous toggle, Emergency Stop (`SPACE`), synchronized Race Recording
    (Raw MP4 + Overlay MP4 + CSV), and Screenshot capture with zero crashes.
"""

import csv
import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QApplication
import pytest

from src.config import TunableProfile, settings
from src.gui import MissionControlWindow
from src.gui.widgets import compute_master_scaled_speeds


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    """Provide a singleton offscreen PyQt6 QApplication for GUI tests.

    Description:
        Reuses any existing QApplication instance to avoid Qt lifecycle conflicts.

    Args:
        None.

    Returns:
        QApplication: Active Qt application singleton.
    """
    existing = QApplication.instance()
    if existing is not None:
        return existing
    return QApplication([])


def _write_sample_video(directory: Path, filename: str = "clip.mp4") -> Path:
    """Create a small synthetic MP4 video inside ``directory`` for GUI video tests.

    Description:
        Writes 6 frames of a white-mat track image so ``VideoFilePlayer`` can
        be exercised end-to-end inside ``MissionControlWindow``.

    Args:
        directory (Path): Target directory acting as ``data/``.
        filename (str): Output filename.

    Returns:
        Path: Path to the created MP4 video.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    fourcc = cv2.VideoWriter_fourcc(*settings.RECORDER_VIDEO_FOURCC)
    writer = cv2.VideoWriter(str(path), fourcc, 25.0, (320, 240))
    assert writer.isOpened()
    for _ in range(6):
        frame = np.full((240, 320, 3), 215, dtype=np.uint8)
        cv2.line(frame, (80, 239), (120, 120), (20, 20, 20), 6)
        cv2.line(frame, (240, 239), (200, 120), (20, 20, 20), 6)
        cv2.line(frame, (160, 239), (160, 140), (20, 20, 20), 6)
        writer.write(frame)
    writer.release()
    return path


class TestMissionControlGUI:
    """End-to-end headless GUI verification across all dashboard workflows.

    Description:
        Validates non-blocking tick execution, theme switching, video controls,
        global keyboard hotkeys, synchronized race recording, and clean exit.
    """

    def test_simulation_themes_manual_keys_estop_and_recording(
        self,
        qapp: QApplication,
        tmp_path: Path,
    ) -> None:
        """Verify full interactive GUI workflow in Simulation and Video File modes.

        Description:
            Instantiates ``MissionControlWindow``, steps across simulator
            themes, tests manual WASD + Emergency Stop (`SPACE`) hotkeys,
            records 5 synchronized frames (verifying Raw MP4, Overlay MP4, and
            CSV header), captures a PNG screenshot, switches to Video File mode
            for Pause/Step/Replay, and closes cleanly.

        Args:
            qapp (QApplication): Offscreen Qt application fixture.
            tmp_path (Path): Pytest temporary directory for isolated media/recordings.

        Returns:
            None.
        """
        data_dir = tmp_path / "data"
        rec_dir = tmp_path / "recordings"
        _write_sample_video(data_dir, "test_run.mp4")

        win = MissionControlWindow(
            data_dir=data_dir,
            recordings_dir=rec_dir,
            auto_start_timer=False,
        )
        try:
            assert win.active_source == settings.SOURCE_SIMULATION
            assert win.autopilot.mode == settings.MODE_AUTONOMOUS

            # Tick simulation across all 3 track themes
            for theme_name in settings.SIM_AVAILABLE_THEMES:
                win.switch_sim_theme(theme_name)
                win.tick()
                win.tick()

            # Start synchronized recording, tick 5 frames, then stop
            win.toggle_recording()
            assert win.recorder.is_recording is True
            for _ in range(5):
                win.tick()
            win.toggle_recording()
            assert win.recorder.is_recording is False
            paths = win.recorder.session_paths
            assert paths is not None
            assert paths.raw_video_path.exists()
            assert paths.overlay_video_path.exists()
            assert paths.telemetry_csv_path.exists()

            with paths.telemetry_csv_path.open("r", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            assert tuple(rows[0]) == ("time", "frame", "wheel", "speed")
            assert len(rows) == 6  # header + 5 recorded frames

            # Screenshot capture
            shot = win.capture_screenshot()
            assert shot is not None and shot.exists()

            # Toggle to MANUAL mode via 'M' key and drive forward-right via W + D
            m_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_M, Qt.KeyboardModifier.NoModifier)
            assert win.eventFilter(win, m_ev) is True
            assert win.autopilot.mode == settings.MODE_MANUAL

            w_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier)
            d_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_D, Qt.KeyboardModifier.NoModifier)
            win.eventFilter(win, w_ev)
            win.eventFilter(win, d_ev)
            win.tick()
            assert win._last_command.wheel_pct > 50.0
            assert win._last_command.speed_pct > 0.0

            # SPACE triggers immediate Emergency Stop
            space_ev = QKeyEvent(
                QEvent.Type.KeyPress,
                Qt.Key.Key_Space,
                Qt.KeyboardModifier.NoModifier,
            )
            assert win.eventFilter(win, space_ev) is True
            assert win.autopilot.is_emergency_stopped is True
            assert win.autopilot.mode == settings.MODE_STOPPED

            # Switch to Video File mode and exercise Pause / Step / Replay
            win.switch_source(settings.SOURCE_VIDEO_FILE)
            assert win.active_source == settings.SOURCE_VIDEO_FILE
            win.toggle_play_pause()
            win.step_single_frame()
            win.replay_or_reset()
            win.tick()
        finally:
            win.close()
            qapp.processEvents()

    def test_paused_sim_no_duplicate_recording_and_tuning_preserves_block_size(
        self,
        qapp: QApplication,
        tmp_path: Path,
    ) -> None:
        """Verify paused simulation skips recording duplicates and TuningPanel preserves block size.

        Description:
            Confirms pausing simulation during an active recording freezes the
            recorded frame count, and moving sliders in ``TuningPanel`` does
            not overwrite a custom ``adaptive_block_size``.

        Args:
            qapp (QApplication): Offscreen Qt application fixture.
            tmp_path (Path): Pytest temporary directory.

        Returns:
            None.
        """
        win = MissionControlWindow(
            data_dir=tmp_path / "empty_data",
            recordings_dir=tmp_path / "rec",
            auto_start_timer=False,
        )
        try:
            win.toggle_recording()
            win.tick()
            win.tick()
            assert win.recorder.frames_recorded == 2

            # Pausing simulation must NOT record frozen duplicate frames
            win.toggle_play_pause()
            win.tick()
            win.tick()
            assert win.recorder.frames_recorded == 2
            win.toggle_recording()

            # Custom adaptive_block_size must survive slider updates
            custom = TunableProfile(adaptive_block_size=41, target_cruise_speed_pct=78.0)
            win._tuning_panel.apply_profile(custom)
            win._tuning_panel._kp_slider.setValue(62)
            built = win._tuning_panel.build_profile()
            assert built.adaptive_block_size == 41
            assert built.pid_kp == pytest.approx(62.0)

            # Verify 2-tab sidebar ("Control" + "Advanced Tuning") & tooltips on every advanced slider
            assert win._sidebar_tabs.count() == 2
            assert win._sidebar_tabs.tabText(0) == "Control"
            assert win._sidebar_tabs.tabText(1) == "Advanced Tuning"
            for slider in (
                win._tuning_panel._roi_slider,
                win._tuning_panel._kp_slider,
                win._tuning_panel._ki_slider,
                win._tuning_panel._kd_slider,
                win._tuning_panel._ff_slider,
                win._tuning_panel._max_spd_slider,
                win._tuning_panel._min_spd_slider,
                win._tuning_panel._contrast_slider,
                win._tuning_panel._trim_slider,
                win._tuning_panel._cam_offset_slider,
            ):
                assert len(slider.toolTip().strip()) > 10
            assert len(win._tuning_panel._invert_steer_chk.toolTip().strip()) > 10
            win._tuning_panel._trim_slider.setValue(6)
            win._tuning_panel._cam_offset_slider.setValue(-4)
            win._tuning_panel._invert_steer_chk.setChecked(True)
            cal_profile = win._tuning_panel.build_profile()
            assert cal_profile.steering_trim == 6
            assert cal_profile.camera_center_offset_pct == pytest.approx(-4.0)
            assert cal_profile.invert_steering is True

            # Verify Master Drive Speed presets proportionally scale cruise, straight & curve speeds
            for _label, preset_pct in settings.MASTER_SPEED_PRESETS:
                win._master_speed_panel.set_master_speed(preset_pct, emit=True)
                exp_cruise, exp_straight, exp_curve = compute_master_scaled_speeds(preset_pct)
                assert win._profile.target_cruise_speed_pct == pytest.approx(exp_cruise)
                assert win._profile.max_straight_speed_pct == pytest.approx(exp_straight)
                assert win._profile.min_curve_speed_pct == pytest.approx(exp_curve)

            # Verify responsive 1280x680 (150% DPI) layout keeps Emergency Stop 100% unclipped
            win.resize(1280, 680)
            win.show()
            qapp.processEvents()
            estop_bottom = win._estop_btn.mapTo(win, win._estop_btn.rect().bottomLeft()).y()
            assert estop_bottom < win.height()

            # Auto-Recovery Reverse toggle defaults True in Simulation and toggles cleanly
            assert win.autopilot.auto_recovery_enabled is True
            win._recovery_chk.setChecked(False)
            assert win.autopilot.auto_recovery_enabled is False
        finally:
            win.close()
            qapp.processEvents()

    def test_live_rc_switch_is_non_blocking_and_watchdog_holds_stop(
        self,
        qapp: QApplication,
        tmp_path: Path,
    ) -> None:
        """Verify switching to offline Live RC Car never freezes UI and enforces watchdog stop.

        Description:
            Switches to ``SOURCE_LIVE_RC_CAR`` with an unreachable RTSP URL,
            confirms the UI switch completes non-blockingly (< 0.5 s) in
            ``MANUAL`` mode, then simulates an AUTONOMOUS stream timeout and
            asserts neutral ``(50%, 0%)`` safe stop is commanded.

        Args:
            qapp (QApplication): Offscreen Qt application fixture.
            tmp_path (Path): Pytest temporary directory.

        Returns:
            None.
        """
        win = MissionControlWindow(
            data_dir=tmp_path / "empty_data",
            recordings_dir=tmp_path / "rec",
            auto_start_timer=False,
        )
        try:
            win._rtsp_input.setText("rtsp://127.0.0.1:1/unreachable")
            t0 = time.monotonic()
            win.switch_source(settings.SOURCE_LIVE_RC_CAR)
            elapsed = time.monotonic() - t0
            assert elapsed < 0.5
            assert win.active_source == settings.SOURCE_LIVE_RC_CAR
            assert win.autopilot.mode == settings.MODE_MANUAL
            assert win.autopilot.auto_recovery_enabled is False

            # Simulate AUTONOMOUS mode with stalled RTSP stream past watchdog timeout
            win.autopilot.set_mode(settings.MODE_AUTONOMOUS)
            win._last_live_frame_mono = (
                time.monotonic() - settings.LIVE_STREAM_WATCHDOG_TIMEOUT_SEC - 0.5
            )
            win.tick()
            assert win._last_command.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_CENTER)
            assert win._last_command.speed_pct == pytest.approx(settings.SPEED_PERCENT_MIN)
            assert win._live_watchdog_tripped is True
        finally:
            win.close()
            qapp.processEvents()

    def test_manual_keypress_dispatches_udp_immediately_under_10ms_with_blocked_camera(
        self,
        qapp: QApplication,
        tmp_path: Path,
    ) -> None:
        """Verify manual WASD keypress sends UDP in <10 ms immediately without waiting for video ticks.

        input: qapp (QApplication), tmp_path (Path)
        output: None
        """
        from src.hardware import RCCarDriver

        class _CaptureSocket:
            """In-memory UDP socket capturing transmitted packets and timestamps.

            input: none
            output: initialized socket stub
            """

            def __init__(self) -> None:
                """Initialize packet log list.

                input: none
                output: None
                """
                self.packets: list[bytes] = []

            def sendto(self, data: bytes, _addr: object) -> int:
                """Record outgoing UDP packet bytes immediately.

                input: data (bytes), _addr (object)
                output: length of transmitted payload in bytes
                """
                self.packets.append(bytes(data))
                return len(data)

        win = MissionControlWindow(
            data_dir=tmp_path / "empty_data",
            recordings_dir=tmp_path / "rec",
            auto_start_timer=False,
        )
        sock = _CaptureSocket()
        driver = RCCarDriver(sock=sock, heartbeat_interval_sec=0.5)
        driver.connect()
        try:
            # Verify single-shot timer prevents Qt event-loop pile-up
            assert win._timer.isSingleShot() is True

            # Put window in Live RC Car MANUAL mode with no camera frames arriving
            win._active_source = settings.SOURCE_LIVE_RC_CAR
            win._rc_driver = driver
            win._autopilot.set_mode(settings.MODE_MANUAL)
            sock.packets.clear()

            # Press W without calling tick() -> UDP packet must dispatch immediately in < 10 ms
            w_down = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier)
            t0 = time.perf_counter()
            win.eventFilter(win, w_down)
            press_ms = (time.perf_counter() - t0) * settings.MS_PER_SECOND
            assert press_ms < 10.0
            assert len(sock.packets) >= 1
            assert sock.packets[-1][settings.UDP_THROTTLE_BYTE_INDEX] > settings.THROTTLE_BYTE_STOP

            # OS key auto-repeat Release/Press while holding W must be ignored (never send STOP!)
            sock.packets.clear()
            w_repeat_rel = QKeyEvent(
                QEvent.Type.KeyRelease,
                Qt.Key.Key_W,
                Qt.KeyboardModifier.NoModifier,
                "",
                True,
            )
            win.eventFilter(win, w_repeat_rel)
            assert win._manual_keys.forward is True
            assert len(sock.packets) == 0

            # Real Release W -> neutral stop packet must dispatch immediately in < 10 ms
            sock.packets.clear()
            w_up = QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_W, Qt.KeyboardModifier.NoModifier)
            t1 = time.perf_counter()
            win.eventFilter(win, w_up)
            release_ms = (time.perf_counter() - t1) * settings.MS_PER_SECOND
            assert release_ms < 10.0
            assert len(sock.packets) >= 1
            assert sock.packets[-1][settings.UDP_THROTTLE_BYTE_INDEX] == settings.THROTTLE_BYTE_STOP
        finally:
            win._rc_driver = None
            driver.disconnect()
            win.close()
            qapp.processEvents()

    def test_layout_independent_scancode_manual_drive_and_focus_loss_safe_stop(
        self,
        qapp: QApplication,
        tmp_path: Path,
    ) -> None:
        """Verify Hebrew/layout-independent physical scan codes drive W+D simultaneously and focus loss stops safely.

        input: qapp (QApplication), tmp_path (Path)
        output: None
        """
        from PyQt6.QtGui import QFocusEvent
        from src.hardware import RCCarDriver

        class _CaptureSocket:
            """In-memory UDP socket stub recording transmitted packets.

            input: none
            output: initialized socket stub
            """

            def __init__(self) -> None:
                """Initialize packet list.

                input: none
                output: None
                """
                self.packets: list[bytes] = []

            def sendto(self, data: bytes, _addr: object) -> int:
                """Store transmitted packet bytes.

                input: data (bytes), _addr (object)
                output: payload byte length
                """
                self.packets.append(bytes(data))
                return len(data)

        win = MissionControlWindow(
            data_dir=tmp_path / "empty_data",
            recordings_dir=tmp_path / "rec",
            auto_start_timer=False,
        )
        sock = _CaptureSocket()
        driver = RCCarDriver(sock=sock, heartbeat_interval_sec=0.5)
        driver.connect()
        try:
            win._active_source = settings.SOURCE_LIVE_RC_CAR
            win._rc_driver = driver
            win._autopilot.set_mode(settings.MODE_MANUAL)
            sock.packets.clear()

            # Simulate Hebrew layout keypresses: Qt key is non-Latin (Key_Apostrophe / Hebrew Gimel),
            # while physical Windows hardware scan codes are W (17) and D (32) held simultaneously!
            w_heb = QKeyEvent(
                QEvent.Type.KeyPress,
                Qt.Key.Key_Apostrophe,
                Qt.KeyboardModifier.NoModifier,
                settings.WIN_SCANCODE_W,
                settings.WIN_VK_W,
                0,
                "'",
            )
            d_heb = QKeyEvent(
                QEvent.Type.KeyPress,
                Qt.Key.Key_unknown,
                Qt.KeyboardModifier.NoModifier,
                settings.WIN_SCANCODE_D,
                settings.WIN_VK_D,
                0,
                "ג",
            )
            win.eventFilter(win, w_heb)
            win.eventFilter(win, d_heb)
            assert win._manual_keys.forward is True
            assert win._manual_keys.right is True
            assert len(sock.packets) >= 2
            assert sock.packets[-1][settings.UDP_THROTTLE_BYTE_INDEX] > settings.THROTTLE_BYTE_STOP
            assert sock.packets[-1][settings.UDP_STEERING_BYTE_INDEX] > settings.STEERING_BYTE_CENTER

            # Window loses focus (Alt-Tab / focusOutEvent) -> MUST immediately zero throttle & center steering!
            sock.packets.clear()
            win.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
            assert win._manual_keys.forward is False
            assert win._manual_keys.right is False
            assert len(sock.packets) >= 1
            assert sock.packets[-1][settings.UDP_THROTTLE_BYTE_INDEX] == settings.THROTTLE_BYTE_STOP
            assert win._last_command.wheel_pct == pytest.approx(settings.WHEEL_PERCENT_CENTER)
            assert win._last_command.speed_pct == pytest.approx(settings.SPEED_PERCENT_MIN)
        finally:
            win._rc_driver = None
            driver.disconnect()
            win.close()
            qapp.processEvents()
