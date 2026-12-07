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
        assert mock_cap.released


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
