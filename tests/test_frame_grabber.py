"""Unit tests for zero-lag LatestFrameGrabber and VideoFilePlayer.

Description:
    Verifies that ``LatestFrameGrabber`` drops stale frames continuously in its
    background thread so consumers always receive only the newest frame without
    buffer lag, and validates Play, Pause, Loop, Step-Frame, and Replay
    behavior on ``VideoFilePlayer``.
"""

from pathlib import Path
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config import settings
from src.hardware import LatestFrameGrabber, VideoFilePlayer


class MockFastCapture:
    """Synthetic high-rate OpenCV VideoCapture stub tagging each frame with its index.

    Description:
        Produces numbered frames rapidly so tests can deterministically prove
        ``LatestFrameGrabber`` discards old frames rather than queuing them.
    """

    def __init__(self, opened: bool = True, frame_delay_sec: float = 0.002) -> None:
        """Initialize mock capture generator state.

        Description:
            Configures open state and simulated inter-frame production period.

        Args:
            opened (bool): Value returned by ``isOpened()``.
            frame_delay_sec (float): Sleep duration per generated frame.

        Returns:
            None.
        """
        self._opened: bool = opened
        self._delay: float = frame_delay_sec
        self._counter: int = 0
        self.released: bool = False

    def isOpened(self) -> bool:
        """Return whether the synthetic stream is open.

        Description:
            Mirrors ``cv2.VideoCapture.isOpened()``.

        Args:
            None.

        Returns:
            bool: Open status.
        """
        return self._opened

    def get(self, prop_id: int) -> float:
        """Return nominal FPS when queried for ``CAP_PROP_FPS``.

        Description:
            Mirrors ``cv2.VideoCapture.get()``.

        Args:
            prop_id (int): OpenCV property identifier.

        Returns:
            float: Nominal property value.
        """
        if prop_id == cv2.CAP_PROP_FPS:
            return settings.DEFAULT_VIDEO_FPS
        return 0.0

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Produce a small BGR frame encoded with the monotonic frame number.

        Description:
            Encodes the frame counter into pixel ``[0, 0, 0]`` (mod 255) and
            increments the counter on every call.

        Args:
            None.

        Returns:
            Tuple[bool, Optional[np.ndarray]]: ``(True, frame)`` while open.
        """
        if not self._opened:
            return (False, None)
        if self._delay > 0.0:
            time.sleep(self._delay)
        self._counter += 1
        frame = np.full((16, 16, 3), self._counter % 255, dtype=np.uint8)
        return (True, frame)

    def release(self) -> None:
        """Mark the mock capture as released and closed.

        Description:
            Mirrors ``cv2.VideoCapture.release()``.

        Args:
            None.

        Returns:
            None.
        """
        self._opened = False
        self.released = True


def _create_test_video(path: Path, num_frames: int = 6) -> Path:
    """Write a small synthetic MP4 video with distinguishable per-frame intensities.

    Description:
        Helper creating a temporary local MP4 video to test ``VideoFilePlayer``.

    Args:
        path (Path): Destination ``.mp4`` file path.
        num_frames (int): Number of frames to encode.

    Returns:
        Path: Path to the created video file.
    """
    fourcc = cv2.VideoWriter_fourcc(*settings.RECORDER_VIDEO_FOURCC)
    writer = cv2.VideoWriter(str(path), fourcc, settings.DEFAULT_VIDEO_FPS, (64, 48))
    assert writer.isOpened()
    for idx in range(num_frames):
        intensity = int((idx + 1) * 35) % 255
        frame = np.full((48, 64, 3), intensity, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


class TestLatestFrameGrabber:
    """Tests zero-lag latest-frame grabbing and thread lifecycle management.

    Description:
        Validates stale-frame discarding, frame copy isolation, failed open
        handling, and clean shutdown.
    """

    def test_drops_stale_frames_and_returns_newest_frame(self) -> None:
        """Verify slow consumer receives latest frame and drops intermediate backlog.

        Description:
            Allows the producer thread to emit many frames before reading, then
            confirms ``dropped_frames > 0`` and ``frame_id`` jumps to the latest.

        Args:
            None.

        Returns:
            None.
        """
        mock_cap = MockFastCapture(opened=True, frame_delay_sec=0.002)
        with LatestFrameGrabber(
            source="rtsp://mock",
            capture_factory=lambda _: mock_cap,
        ) as grabber:
            assert grabber.is_running
            assert grabber.is_opened
            time.sleep(0.08)
            first = grabber.read_latest(copy=True)
            assert first is not None
            assert first.frame_id > 5
            assert grabber.dropped_frames >= first.frame_id - 2

            # Mutating returned copy must not corrupt internal frame buffer
            first.frame[:] = 0
            time.sleep(0.04)
            second = grabber.read_latest(copy=True)
            assert second is not None
            assert second.frame_id > first.frame_id

        assert not grabber.is_running
        assert mock_cap.released

    def test_failed_open_returns_false_cleanly(self) -> None:
        """Verify failed capture open does not launch background thread.

        Description:
            Ensures ``start()`` returns False cleanly when camera/RTSP is unreachable.

        Args:
            None.

        Returns:
            None.
        """
        mock_cap = MockFastCapture(opened=False)
        grabber = LatestFrameGrabber(
            source="rtsp://unreachable",
            capture_factory=lambda _: mock_cap,
        )
        assert grabber.start() is False
        assert not grabber.is_running
        assert not grabber.is_opened
        assert grabber.read_latest() is None
        assert grabber.last_error is not None
        assert mock_cap.released

    def test_non_blocking_start_does_not_freeze_caller_thread(self) -> None:
        """Verify blocking=False returns immediately while capture opens in background.

        Description:
            Simulates a slow RTSP handshake (0.12 s) and asserts ``start(blocking=False)``
            returns almost instantaneously without stalling the caller, then
            delivers frames once the background thread completes connection.

        Args:
            None.

        Returns:
            None.
        """
        mock_cap = MockFastCapture(opened=True, frame_delay_sec=0.002)

        def _slow_factory(_source: object) -> MockFastCapture:
            """Simulate delayed network stream handshake before returning capture.

            Description:
                Delays capture open to prove caller thread does not block.

            Args:
                _source (object): Unused stream source identifier.

            Returns:
                MockFastCapture: Ready mock capture after simulated delay.
            """
            time.sleep(0.12)
            return mock_cap

        grabber = LatestFrameGrabber(
            source="rtsp://slow-handshake",
            capture_factory=_slow_factory,
            reconnect_delay_sec=0.02,
        )
        t0 = time.monotonic()
        started = grabber.start(blocking=False)
        elapsed_start = time.monotonic() - t0
        try:
            assert started is True
            assert elapsed_start < 0.08
            deadline = time.monotonic() + 1.0
            pkt = None
            while pkt is None and time.monotonic() < deadline:
                pkt = grabber.read_latest(copy=True)
                time.sleep(0.01)
            assert pkt is not None
            assert grabber.is_opened is True
            assert grabber.last_error is None
        finally:
            grabber.stop()

        assert not grabber.is_running
        assert mock_cap.released

    def test_stream_drop_triggers_auto_reconnect_and_recovery(self) -> None:
        """Verify repeated read failures trigger automatic reconnect via reconnect_delay_sec.

        Description:
            First mock capture fails after 2 frames; second mock capture
            recovers cleanly. Asserts ``reconnect_attempts >= 1`` and frames
            continue arriving seamlessly after reconnection.

        Args:
            None.

        Returns:
            None.
        """
        class _DroppingCapture(MockFastCapture):
            """Mock capture that stops yielding frames after a fixed quota.

            Description:
                Simulates an abrupt WiFi RTSP dropout mid-race.
            """

            def __init__(self, fail_after: int) -> None:
                """Initialize dropout threshold counter.

                Description:
                    Configures how many valid frames emit before failing.

                Args:
                    fail_after (int): Valid frame count prior to dropout.

                Returns:
                    None.
                """
                super().__init__(opened=True, frame_delay_sec=0.001)
                self._fail_after = fail_after

            def read(self) -> Tuple[bool, Optional[np.ndarray]]:
                """Return frames until quota expires, then simulate stream drop.

                Description:
                    Triggers grabber consecutive-failure reconnect logic.

                Args:
                    None.

                Returns:
                    Tuple[bool, Optional[np.ndarray]]: Valid frame or failure.
                """
                if self._counter >= self._fail_after:
                    return (False, None)
                return super().read()

        first_cap = _DroppingCapture(fail_after=2)
        second_cap = MockFastCapture(opened=True, frame_delay_sec=0.002)
        attempts = {"count": 0}

        def _recovering_factory(_source: object) -> MockFastCapture:
            """Return failing capture first, then healthy capture on reconnect.

            Description:
                Verifies automatic capture replacement after stream loss.

            Args:
                _source (object): Unused stream identifier.

            Returns:
                MockFastCapture: Capture instance for this open attempt.
            """
            attempts["count"] += 1
            return first_cap if attempts["count"] == 1 else second_cap

        grabber = LatestFrameGrabber(
            source="rtsp://flaky-wifi",
            capture_factory=_recovering_factory,
            poll_sleep_sec=0.001,
            reconnect_delay_sec=0.02,
        )
        assert grabber.start(blocking=True) is True
        try:
            deadline = time.monotonic() + 1.5
            while grabber.frames_grabbed < 5 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert grabber.reconnect_attempts >= 1
            assert grabber.frames_grabbed >= 5
            assert first_cap.released is True
            assert grabber.is_opened is True
        finally:
            grabber.stop()

        assert second_cap.released is True

    def test_low_latency_grab_retrieve_returns_newest_frame_and_valid_frame_age_ms(self) -> None:
        """Verify LatestFrameGrabber uses grab/retrieve, returns newest frame, and exposes frame_age_ms.

        input: none
        output: None
        """
        class _GrabRetrieveCapture(MockFastCapture):
            """Mock capture implementing separate grab() and retrieve() methods.

            input: none
            output: initialized grab/retrieve capture mock
            """

            def __init__(self) -> None:
                """Initialize grab counter and cached frame slot.

                input: none
                output: None
                """
                super().__init__(opened=True, frame_delay_sec=0.002)
                self.grab_calls: int = 0
                self._cached: Optional[np.ndarray] = None

            def grab(self) -> bool:
                """Advance the simulated stream by one frame without decoding.

                input: none
                output: True when next frame is ready
                """
                self.grab_calls += 1
                ok, frame = super().read()
                self._cached = frame if ok else None
                return ok

            def retrieve(self) -> Tuple[bool, Optional[np.ndarray]]:
                """Return the most recently grabbed frame buffer.

                input: none
                output: tuple of (success, frame)
                """
                return (self._cached is not None, self._cached)

        cap = _GrabRetrieveCapture()
        grabber = LatestFrameGrabber(
            source="rtsp://low-latency-test",
            capture_factory=lambda _s: cap,
            poll_sleep_sec=0.001,
        )
        assert grabber.start(blocking=True) is True
        try:
            deadline = time.monotonic() + 1.0
            while grabber.frames_grabbed < 8 and time.monotonic() < deadline:
                time.sleep(0.005)
            pkt = grabber.read_latest(copy=True)
            assert pkt is not None
            assert cap.grab_calls >= 8
            assert pkt.frame_id >= 8
            assert 0.0 <= pkt.frame_age_ms < 500.0
            assert 0.0 <= grabber.frame_age_ms < 500.0
            assert grabber.capture_interval_ms >= 0.0
        finally:
            grabber.stop()

    def test_get_latest_frame_never_blocks_during_slow_cap_grab(self) -> None:
        """Verify get_latest_frame never contends on locks while cap.grab blocks on network I/O.

        input: none
        output: None
        """
        import threading

        grab_entered = threading.Event()
        release_grab = threading.Event()

        class _SlowGrabCapture(MockFastCapture):
            """Mock capture that yields one frame quickly, then blocks inside grab().

            input: none
            output: initialized slow-grab capture mock
            """

            def __init__(self) -> None:
                """Initialize frame counter and cached image slot.

                input: none
                output: None
                """
                super().__init__(opened=True, frame_delay_sec=0.0)
                self._cached: Optional[np.ndarray] = None

            def grab(self) -> bool:
                """Yield frame 1 immediately, then stall inside grab() until released.

                input: none
                output: True when a frame was grabbed
                """
                if self._counter >= 1:
                    grab_entered.set()
                    release_grab.wait(timeout=0.5)
                    return False
                ok, frame = super().read()
                self._cached = frame if ok else None
                return ok

            def retrieve(self) -> Tuple[bool, Optional[np.ndarray]]:
                """Return cached frame from the latest grab().

                input: none
                output: tuple of (success, frame)
                """
                return (self._cached is not None, self._cached)

        # Confirm default RTSP options include zero-delay UDP-first with TCP fallback
        default_opts = LatestFrameGrabber._resolve_rtsp_option_candidates(
            settings.RTSP_DEFAULT_TRANSPORT
        )
        assert "max_delay;0" in default_opts[0]
        assert "rtsp_transport;udp" in default_opts[0]
        assert "rtsp_transport;tcp" in default_opts[1]

        cap = _SlowGrabCapture()
        grabber = LatestFrameGrabber(
            source="rtsp://slow-grab-test",
            capture_factory=lambda _s: cap,
            poll_sleep_sec=0.001,
        )
        assert grabber.start(blocking=True) is True
        try:
            assert grab_entered.wait(timeout=1.0) is True
            t0 = time.perf_counter()
            pkt = grabber.get_latest_frame(copy=True)
            elapsed_ms = (time.perf_counter() - t0) * settings.MS_PER_SECOND
            assert pkt is not None
            assert pkt.frame_id == 1
            assert elapsed_ms < 10.0
        finally:
            release_grab.set()
            grabber.stop()

    def test_isolated_stream_grabber_freshness_gate_and_clean_spawn_shutdown(self) -> None:
        """Verify freshness gate drops stale frames and Windows spawn-safe IsolatedStreamGrabber stops cleanly.

        input: none
        output: None
        """
        from src.hardware import IsolatedStreamGrabber

        # 1. Freshness gate drops stale frame exceeding max_age_ms
        mock_cap = MockFastCapture(opened=True, frame_delay_sec=0.002)
        grabber_fb = IsolatedStreamGrabber(
            source="rtsp://freshness-test",
            use_process=False,
            capture_factory=lambda _s: mock_cap,
            max_frame_age_ms=250.0,
        )
        assert grabber_fb.start(blocking=True) is True
        try:
            deadline = time.monotonic() + 1.0
            fresh_pkt = None
            while fresh_pkt is None and time.monotonic() < deadline:
                fresh_pkt = grabber_fb.read_fresh(copy=True, max_age_ms=250.0)
                time.sleep(0.005)
            assert fresh_pkt is not None
            assert fresh_pkt.is_stale is False

            # Ultra-tight 0.0 ms freshness gate rejects aged frame cleanly
            time.sleep(0.015)
            stale_res = grabber_fb.read_fresh(copy=True, max_age_ms=0.001)
            assert stale_res is None
            assert grabber_fb.stale_frames_dropped >= 1
        finally:
            grabber_fb.stop()

        # 2. Real Windows spawn-safe OS process starts non-blockingly and terminates with zero orphans
        proc_grabber = IsolatedStreamGrabber(
            source="rtsp://127.0.0.1:1/unreachable",
            use_process=True,
            reconnect_delay_sec=0.05,
        )
        t0 = time.monotonic()
        assert proc_grabber.start(blocking=False) is True
        assert (time.monotonic() - t0) < 0.5
        assert proc_grabber.is_running is True
        proc_grabber.stop()
        assert proc_grabber.is_running is False
        assert proc_grabber._proc is None
        assert proc_grabber._shm is None

    def test_isolated_stream_grabber_shm_zero_copy_round_trip(self, tmp_path: Path) -> None:
        """Verify spawn-safe SharedMemory double-buffer delivers live frames cleanly with zero orphan handles.

        input: tmp_path (Path) pytest temporary directory fixture
        output: None
        """
        from src.hardware import IsolatedStreamGrabber

        video_path = tmp_path / "shm_test.mp4"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            30.0,
            (160, 120),
        )
        try:
            for idx in range(12):
                frame = np.full((120, 160, 3), (idx * 15) % 255, dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()

        grabber = IsolatedStreamGrabber(
            source=str(video_path),
            use_process=True,
            max_frame_age_ms=1000.0,
            reconnect_delay_sec=0.05,
        )
        assert grabber.start(blocking=False) is True
        try:
            deadline = time.monotonic() + 5.0
            pkt = None
            while pkt is None and time.monotonic() < deadline:
                pkt = grabber.read_fresh(copy=True, max_age_ms=1000.0)
                time.sleep(0.02)
            assert pkt is not None
            assert pkt.frame.shape == (120, 160, 3)
            assert pkt.frame_id >= 1
            assert pkt.is_stale is False
        finally:
            grabber.stop()
        assert grabber.is_running is False
        assert grabber._proc is None
        assert grabber._shm is None

    def test_rtsp_backend_selection_ffmpeg_pipe_cmd_and_stopwatch_panel(self) -> None:
        """Verify zero-buffer RTSP backend resolution, single-threaded FFmpeg command flags, and stopwatch UI panel.

        input: none
        output: None
        """
        from scripts.track_setup import TrackSetupWizard
        from src.hardware import (
            IsolatedStreamGrabber,
            build_ffmpeg_pipe_command,
            resolve_rtsp_backend,
        )

        # 1. Explicit opencv and local-file sources resolve cleanly to opencv
        assert resolve_rtsp_backend("opencv", "rtsp://172.16.11.1/live/ch00_1") == ("opencv", "CV")
        assert resolve_rtsp_backend("auto", "data/4.mp4") == ("opencv", "CV")
        auto_backend, auto_tag = resolve_rtsp_backend("auto", "rtsp://172.16.11.1/live/ch00_1")
        assert auto_backend in settings.VALID_RTSP_BACKENDS
        assert auto_tag in ("PYAV", "FFMPEG", "CV")

        # 2. Hardened OpenCV RTSP options include zero-buffer & socket buffer_size flags
        udp_opts = LatestFrameGrabber._resolve_rtsp_option_candidates(settings.RTSP_TRANSPORT_UDP)[0]
        for token in (
            "rtsp_transport;udp",
            "fflags;nobuffer",
            "flags;low_delay",
            "probesize;32",
            "analyzeduration;0",
            "reorder_queue_size;0",
            "max_delay;0",
            "buffer_size;262144",
        ):
            assert token in udp_opts

        # 3. Direct FFmpeg subprocess pipe command enforces single-threaded decode & low-bandwidth yuv420p
        cmd = build_ffmpeg_pipe_command("rtsp://172.16.11.1/live/ch00_1", "udp", 640, 480)
        assert "-threads" in cmd and cmd[cmd.index("-threads") + 1] == "1"
        assert "nobuffer" in cmd
        assert "low_delay" in cmd
        assert "yuv420p" in cmd
        assert "pipe:1" in cmd

        # 3b. Verify FFmpegPipeZeroLagStream zero-allocation readinto + YUV420p -> BGR conversion + Y-plane view
        import io
        from src.hardware.rtsp_backends import FFmpegPipeZeroLagStream

        w_t, h_t = 32, 24
        src_bgr = np.full((h_t, w_t, 3), (60, 120, 210), dtype=np.uint8)
        yuv_i420 = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2YUV_I420)
        pipe_reader = FFmpegPipeZeroLagStream.__new__(FFmpegPipeZeroLagStream)
        pipe_reader._width = w_t
        pipe_reader._height = h_t
        pipe_reader._yuv_rows = (h_t * 3) // 2
        pipe_reader._frame_bytes = w_t * pipe_reader._yuv_rows
        pipe_reader._yuv_buf = bytearray(pipe_reader._frame_bytes)
        pipe_reader._yuv_mv = memoryview(pipe_reader._yuv_buf)
        pipe_reader._yuv_view = np.frombuffer(pipe_reader._yuv_buf, dtype=np.uint8).reshape(
            (pipe_reader._yuv_rows, w_t)
        )
        pipe_reader._opened = True

        class _FakeProc:
            """Minimal subprocess stub backed by in-memory YUV420p BytesIO pipe.

            input: raw_bytes (bytes) raw YUV420p frame payload
            output: fake Popen stub supporting stdout.readinto and poll()
            """

            def __init__(self, raw_bytes: bytes) -> None:
                """Initialize in-memory stdout pipe.

                input: raw_bytes (bytes)
                output: None
                """
                self.stdout = io.BytesIO(raw_bytes)

            @staticmethod
            def poll() -> None:
                """Report running subprocess status.

                input: none
                output: None
                """
                return None

        pipe_reader._proc = _FakeProc(yuv_i420.tobytes())  # type: ignore[assignment]
        ok_yuv, decoded_bgr = pipe_reader.read_frame()
        assert ok_yuv is True and decoded_bgr is not None
        assert decoded_bgr.shape == (h_t, w_t, 3)
        assert pipe_reader.last_y_plane.shape == (h_t, w_t)
        assert np.mean(np.abs(decoded_bgr.astype(np.float32) - src_bgr.astype(np.float32))) < 4.0

        # 4. Zero-backlog grabber exposes dropped_frames_count, capture_fps, and active_backend_label
        mock_cap = MockFastCapture(opened=True, frame_delay_sec=0.001)
        g = IsolatedStreamGrabber(
            source="rtsp://172.16.11.1/live/ch00_1",
            use_process=False,
            capture_factory=lambda _s: mock_cap,
        )
        assert g.start(blocking=True) is True
        try:
            time.sleep(0.05)
            assert g.dropped_frames_count >= 1
            assert g.capture_fps > 0.0
            assert "CV-" in g.active_backend_label
        finally:
            g.stop()

        # 5. Glass-to-glass stopwatch panel renders valid BGR canvas cleanly
        panel = TrackSetupWizard.render_stopwatch_panel(
            now_wall_sec=time.time(),
            backend_label=f"{auto_tag}-UDP",
            capture_fps=27.5,
            frame_age_ms=8.2,
            dropped_count=12,
        )
        assert panel.shape == (
            settings.STOPWATCH_PANEL_HEIGHT_PX,
            settings.STOPWATCH_PANEL_WIDTH_PX,
            settings.BGR_CHANNEL_COUNT,
        )


class TestVideoFilePlayer:
    """Tests local video playback controls (Play, Pause, Step, Replay, Loop).

    Description:
        Validates offline video control semantics used by the GUI and evaluator.
    """

    def test_play_pause_step_replay_and_loop(self, tmp_path: Path) -> None:
        """Verify complete playback control flow on a synthetic MP4 file.

        Description:
            Exercises ``open``, ``next_frame``, ``pause``, ``step_frame``,
            ``replay``, and loop wraparound at end-of-file.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.

        Returns:
            None.
        """
        video_path = _create_test_video(tmp_path / "sample.mp4", num_frames=4)
        player = VideoFilePlayer(video_path, loop=True)
        assert player.open() is True
        assert player.is_opened
        assert player.total_frames == 4

        f1 = player.next_frame()
        assert f1 is not None and f1.frame_id == 1

        # Pause holds frame 1
        player.pause()
        assert player.is_paused
        f1_held = player.next_frame()
        assert f1_held is not None and f1_held.frame_id == 1

        # Step advances exactly one frame while staying paused
        f2 = player.step_frame()
        assert f2 is not None and f2.frame_id == 2
        assert player.is_paused

        # Resume and advance through EOF -> wraps back to frame 1 when loop=True
        player.play()
        assert not player.is_paused
        f3 = player.next_frame()
        f4 = player.next_frame()
        f_wrap = player.next_frame()
        assert f3 is not None and f3.frame_id == 3
        assert f4 is not None and f4.frame_id == 4
        assert f_wrap is not None and f_wrap.frame_id == 1

        # Replay resets cleanly to frame 1
        player.replay()
        f_replay = player.next_frame()
        assert f_replay is not None and f_replay.frame_id == 1

        # Disable looping -> EOF returns None
        player.loop = False
        _ = player.next_frame()  # 2
        _ = player.next_frame()  # 3
        _ = player.next_frame()  # 4
        assert player.next_frame() is None

        player.close()
        assert not player.is_opened

    def test_stale_frame_150ms_gate_rejects_stalled_and_passes_fresh_frames(self) -> None:
        """Verify calibrated 150 ms freshness gate drops stalled frames while passing fresh frames (< 150 ms).

        input: none
        output: None
        """
        from src.hardware import IsolatedStreamGrabber

        assert abs(settings.MAX_FRESH_FRAME_AGE_MS - 150.0) < 1e-6
        mock_cap = MockFastCapture(opened=True, frame_delay_sec=0.002)
        grabber = IsolatedStreamGrabber(
            source="rtsp://172.16.11.1/live/ch00_1",
            use_process=False,
            capture_factory=lambda _s: mock_cap,
            max_frame_age_ms=settings.MAX_FRESH_FRAME_AGE_MS,
        )
        assert grabber.start(blocking=True) is True
        try:
            time.sleep(0.03)
            # Fresh frame (< 150 ms) passes read_fresh() cleanly
            fresh_pkt = grabber.read_fresh(copy=True)
            assert fresh_pkt is not None
            assert fresh_pkt.is_stale is False
            assert fresh_pkt.frame_age_ms < settings.MAX_FRESH_FRAME_AGE_MS

            # Freeze capture timestamps to simulate a stalled > 150 ms frame -> rejected cleanly
            mock_cap._opened = False
            time.sleep(0.18)
            stalled_pkt = grabber.read_fresh(copy=True)
            assert stalled_pkt is None
            assert grabber.stale_frames_dropped >= 1
        finally:
            grabber.stop()
