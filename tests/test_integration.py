"""End-to-end system integration tests across all autonomous driving subsystems.

Description:
    Verifies two full-stack closed-loop pipelines end-to-end:
      1. Simulated FPV Race + Vision + Autopilot + AR Renderer + Synchronized
         RaceRecorder (raw MP4, overlay MP4, exact ``time,frame,wheel,speed`` CSV).
      2. Live Hardware Stack: threaded ``LatestFrameGrabber`` ->
         ``ColorAgnosticVisionPipeline`` -> ``AutopilotController`` ->
         ``RCCarDriver`` (16-byte XOR-validated UDP packets + 10x Emergency Stop).
      3. Profile Save/Load round-trip propagating cleanly into Vision & Autopilot.
"""

import csv
from pathlib import Path
import time
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from src.config import ProfileManager, TunableProfile, settings
from src.control import AutopilotController
from src.hardware import LatestFrameGrabber, RCCarDriver, UDPProtocol
from src.recorder import RaceRecorder
from src.simulation import SimCarInterface
from src.vision import ColorAgnosticVisionPipeline, TeslaOverlayRenderer


class _IntegrationMockSocket:
    """In-memory UDP socket collecting datagrams for end-to-end live-stack testing.

    Description:
        Captures every transmitted 16-byte UDP control frame and endpoint tuple.
    """

    def __init__(self) -> None:
        """Initialize empty packet capture list.

        Description:
            Prepares assertion storage for live-stack integration tests.

        Args:
            None.

        Returns:
            None.
        """
        self.packets: List[bytes] = []

    def sendto(self, data: bytes, _address: Tuple[str, int]) -> int:
        """Append transmitted UDP datagram bytes to ``self.packets``.

        Description:
            Mimics ``socket.socket.sendto`` cleanly without network I/O.

        Args:
            data (bytes): Outgoing UDP packet.
            _address (Tuple[str, int]): Destination ``(ip, port)``.

        Returns:
            int: Length of transmitted payload.
        """
        self.packets.append(bytes(data))
        return len(data)

    def close(self) -> None:
        """No-op close hook matching socket interface.

        Description:
            Keeps recorded packets inspectable after driver disconnect.

        Args:
            None.

        Returns:
            None.
        """
        return None


class _IntegrationFrameCapture:
    """Synthetic OpenCV VideoCapture streaming prebuilt FPV frames for live-stack tests.

    Description:
        Feeds a synthetic curving FPV frame into ``LatestFrameGrabber`` at high
        rate so the full live RTSP -> Vision -> Autopilot -> UDP chain runs
        deterministically in CI.
    """

    def __init__(self, frame_bgr: np.ndarray) -> None:
        """Store static synthetic FPV frame to emit on every read.

        Description:
            Allows deterministic verification of downstream steering packets.

        Args:
            frame_bgr (np.ndarray): Synthetic BGR FPV camera image.

        Returns:
            None.
        """
        self._frame: np.ndarray = frame_bgr
        self._opened: bool = True

    def isOpened(self) -> bool:
        """Return True while the synthetic capture stream is open.

        Description:
            Mirrors ``cv2.VideoCapture.isOpened()``.

        Args:
            None.

        Returns:
            bool: Open flag.
        """
        return self._opened

    def get(self, prop_id: int) -> float:
        """Return nominal 30 FPS when queried for ``CAP_PROP_FPS``.

        Description:
            Mirrors ``cv2.VideoCapture.get()``.

        Args:
            prop_id (int): OpenCV property identifier.

        Returns:
            float: Nominal FPS or 0.0.
        """
        return settings.DEFAULT_VIDEO_FPS if prop_id == cv2.CAP_PROP_FPS else 0.0

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Yield a copy of the synthetic FPV frame.

        Description:
            Paces reads slightly to avoid busy-spinning CPU during tests.

        Args:
            None.

        Returns:
            Tuple[bool, Optional[np.ndarray]]: ``(True, frame)`` while open.
        """
        if not self._opened:
            return (False, None)
        time.sleep(0.005)
        return (True, self._frame.copy())

    def release(self) -> None:
        """Mark the synthetic stream closed.

        Description:
            Mirrors ``cv2.VideoCapture.release()``.

        Args:
            None.

        Returns:
            None.
        """
        self._opened = False


class TestEndToEndIntegration:
    """Full-stack integration tests across Simulator, Hardware, Vision, Control, and Recorder.

    Description:
        Verifies seamless data flow and strict protocol invariants across all
        coupled packages.
    """

    def test_sim_vision_autopilot_renderer_recorder_pipeline(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify end-to-end closed-loop driving and synchronized MP4/CSV race recording.

        Description:
            Runs 20 closed-loop autonomous ticks on Dark Asphalt theme through
            ``ColorAgnosticVisionPipeline``, ``AutopilotController``,
            ``TeslaOverlayRenderer``, ``SimCarInterface``, and ``RaceRecorder``,
            verifying zero off-track errors, exact auto polarity, decodable
            raw & overlay MP4s, and exact ``time,frame,wheel,speed`` CSV rows.

        Args:
            tmp_path (Path): Pytest temporary directory for recording outputs.

        Returns:
            None.
        """
        profile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        sim = SimCarInterface(theme_name=settings.SIM_THEME_DARK_ASPHALT)
        vision_pipe = ColorAgnosticVisionPipeline(profile=profile)
        autopilot = AutopilotController(profile=profile, initial_mode=settings.MODE_AUTONOMOUS)
        renderer = TeslaOverlayRenderer()
        recorder = RaceRecorder(output_dir=tmp_path)

        num_ticks = 20
        with sim, recorder:
            snap = sim.reset()
            h, w = snap.fpv_frame.shape[:2]
            paths = recorder.start(
                frame_width=w,
                frame_height=h,
                fps=settings.DEFAULT_VIDEO_FPS,
                timestamp_tag="integration_run",
            )
            for _ in range(num_ticks):
                raw = snap.fpv_frame
                vision = vision_pipe.process(raw)
                assert vision.detected_polarity == settings.POLARITY_LIGHT_ON_DARK
                cmd = autopilot.compute_command(vision=vision, dt=settings.SIM_DT_SEC)
                assert settings.WHEEL_PERCENT_MIN <= cmd.wheel_pct <= settings.WHEEL_PERCENT_MAX
                assert settings.SPEED_PERCENT_MIN <= cmd.speed_pct <= settings.SPEED_PERCENT_MAX

                overlay = renderer.render(
                    frame_bgr=raw,
                    vision=vision,
                    wheel_pct=cmd.wheel_pct,
                    speed_pct=cmd.speed_pct,
                    fps=settings.DEFAULT_VIDEO_FPS,
                    mode=cmd.mode,
                )
                assert recorder.write_frame(
                    raw_frame_bgr=raw,
                    overlay_frame_bgr=overlay,
                    wheel_pct=cmd.wheel_pct,
                    speed_pct=cmd.speed_pct,
                    elapsed_time_sec=snap.state.elapsed_time_sec,
                )
                autopilot.apply_to_car(sim, cmd)
                snap = sim.step(dt=settings.SIM_DT_SEC)
                assert snap.state.off_track_violations == 0

        # Verify synchronized artifacts
        for vid_path in (paths.raw_video_path, paths.overlay_video_path):
            cap = cv2.VideoCapture(str(vid_path))
            assert cap.isOpened()
            decoded = 0
            while cap.read()[0]:
                decoded += 1
            cap.release()
            assert decoded == num_ticks

        with paths.telemetry_csv_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        assert tuple(rows[0]) == ("time", "frame", "wheel", "speed")
        assert len(rows) == num_ticks + 1

    def test_live_grabber_to_udp_driver_and_emergency_stop_pipeline(
        self,
        frame_factory: Callable[..., np.ndarray],
    ) -> None:
        """Verify live-stack flow from LatestFrameGrabber through Vision/PID to UDP packets.

        Description:
            Streams a synthetic right-curving white-mat frame into
            ``LatestFrameGrabber``, runs Vision + Autopilot into ``RCCarDriver``,
            verifies valid XOR-checksummed right-turn forward UDP packets are
            transmitted, then triggers Emergency Stop and confirms 10x stop+center
            safety packets terminate the stream.

        Args:
            frame_factory: Pytest synthetic FPV frame generator fixture.

        Returns:
            None.
        """
        right_turn_frame = frame_factory(
            road_luma=215,
            line_luma=20,
            curve_shift_px=145.0,
        )
        mock_cap = _IntegrationFrameCapture(right_turn_frame)
        mock_sock = _IntegrationMockSocket()
        vision_pipe = ColorAgnosticVisionPipeline()
        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)

        grabber = LatestFrameGrabber(
            source="rtsp://mock",
            capture_factory=lambda _: mock_cap,
        )
        driver = RCCarDriver(
            heartbeat_interval_sec=0.04,
            safety_stop_interval_sec=0.0,
            sock=mock_sock,
        )

        with grabber, driver:
            pkt = None
            deadline = time.monotonic() + 1.0
            while pkt is None and time.monotonic() < deadline:
                pkt = grabber.read_latest(copy=True)
                time.sleep(0.01)
            assert pkt is not None

            vision = vision_pipe.process(pkt.frame)
            cmd = autopilot.compute_command(vision=vision, dt=0.033)
            autopilot.apply_to_car(driver, cmd)

            # Confirm at least one valid right-steering forward UDP packet was sent
            assert len(mock_sock.packets) >= 1
            last_drive_pkt = mock_sock.packets[-1]
            assert UDPProtocol.validate_packet(last_drive_pkt)
            steer_b, throttle_b, _, _ = UDPProtocol.decode_bytes(last_drive_pkt)
            assert steer_b > settings.STEERING_BYTE_CENTER
            assert throttle_b > settings.THROTTLE_BYTE_STOP

            # Engage Emergency Stop and verify 10x stop+center packets sent
            mock_sock.packets.clear()
            autopilot.trigger_emergency_stop()
            stop_cmd = autopilot.compute_command(vision=vision, dt=0.033)
            autopilot.apply_to_car(driver, stop_cmd)

        stop_pkt = UDPProtocol.build_stop_packet()
        assert len(mock_sock.packets) >= settings.SAFETY_STOP_PACKET_COUNT
        assert all(p == stop_pkt for p in mock_sock.packets[-settings.SAFETY_STOP_PACKET_COUNT :])

    def test_profile_persistence_propagates_to_vision_and_autopilot(
        self,
        tmp_path: Path,
        white_mat_straight_frame: np.ndarray,
    ) -> None:
        """Verify saved TunableProfile reloads and updates Vision & Autopilot behavior.

        Description:
            Saves a custom speed/polarity profile to JSON, reloads it via
            ``ProfileManager.load``, updates Vision & Autopilot, and confirms
            the new max straight speed takes effect immediately.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.
            white_mat_straight_frame (np.ndarray): White-mat straight test frame.

        Returns:
            None.
        """
        custom = TunableProfile(
            max_straight_speed_pct=90.0,
            min_curve_speed_pct=40.0,
            polarity_mode=settings.POLARITY_DARK_ON_LIGHT,
        )
        saved = ProfileManager.save(custom, tmp_path / "race_profile.json")
        reloaded = ProfileManager.load(saved)

        vision_pipe = ColorAgnosticVisionPipeline()
        autopilot = AutopilotController()
        vision_pipe.update_profile(reloaded)
        autopilot.update_profile(reloaded)

        vision = vision_pipe.process(white_mat_straight_frame)
        cmd = autopilot.compute_command(vision=vision, dt=0.033)
        assert vision.polarity_setting == settings.POLARITY_DARK_ON_LIGHT
        assert cmd.speed_pct > 75.0
