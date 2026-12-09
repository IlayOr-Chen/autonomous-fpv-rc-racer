"""Unit tests for the synchronized RaceRecorder (Raw MP4, Overlay MP4, CSV).

Description:
    Verifies exact output filenames, video readability and frame count parity
    for both raw and overlay MP4 streams, exact CSV schema
    (``time,frame,wheel,speed``), automatic frame resizing resilience,
    context-manager safety, and PNG screenshot capture.
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import settings
from src.recorder import RaceRecorder


def _count_video_frames(video_path: Path) -> int:
    """Decode every frame in a video file and return exact readable frame count.

    Description:
        Verifies the MP4 container finalized cleanly and every written frame is
        decodable by OpenCV.

    Args:
        video_path (Path): Path to the ``.mp4`` file to inspect.

    Returns:
        int: Exact number of successfully decoded frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Could not open recorded video: {video_path}"
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        count += 1
    cap.release()
    return count


class TestRaceRecorder:
    """Verifies synchronized video + CSV recording and error resilience.

    Description:
        Tests all assignment REQ 9 recording guarantees in temporary directories.
    """

    def test_records_synchronized_raw_overlay_and_exact_csv_schema(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify raw MP4, overlay MP4, and telemetry CSV match exact schema & frame count.

        Description:
            Records 12 synchronized frames at 25.0 FPS, stops the recorder,
            decodes both MP4 files, and validates the CSV header
            ``time,frame,wheel,speed`` and every row's values.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.

        Returns:
            None.
        """
        recorder = RaceRecorder(output_dir=tmp_path)
        assert recorder.is_recording is False

        # Writing before start is a safe no-op
        dummy = np.zeros((120, 160, 3), dtype=np.uint8)
        assert recorder.write_frame(dummy, dummy, 50.0, 0.0) is False

        paths = recorder.start(
            frame_width=160,
            frame_height=120,
            fps=25.0,
            timestamp_tag="20261207_120000",
        )
        assert recorder.is_recording is True
        assert paths.raw_video_path.name == "original_20261207_120000.mp4"
        assert paths.overlay_video_path.name == "overlay_20261207_120000.mp4"
        assert paths.telemetry_csv_path.name == "telemetry_20261207_120000.csv"

        num_frames = 12
        for idx in range(num_frames):
            raw = np.full((120, 160, 3), (idx * 18) % 255, dtype=np.uint8)
            overlay = raw.copy()
            cv2.line(overlay, (0, 60), (159, 60), settings.COLOR_YELLOW_CENTER_BGR, 3)
            wheel = 45.0 + idx * 1.5
            speed = 70.0 - idx * 2.0
            assert recorder.write_frame(raw, overlay, wheel, speed) is True

        assert recorder.frames_recorded == num_frames
        stopped_paths = recorder.stop()
        assert stopped_paths == paths
        assert recorder.is_recording is False

        # Idempotent double-stop does not raise
        assert recorder.stop() == paths

        # Verify both videos exist and decode cleanly with exact frame count
        assert _count_video_frames(paths.raw_video_path) == num_frames
        assert _count_video_frames(paths.overlay_video_path) == num_frames

        # Verify exact CSV columns and synchronized values
        with paths.telemetry_csv_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))

        assert tuple(rows[0]) == ("time", "frame", "wheel", "speed")
        assert len(rows) == num_frames + 1

        for idx in range(num_frames):
            t_str, frame_str, wheel_str, speed_str = rows[idx + 1]
            assert float(t_str) == pytest.approx(idx / 25.0, abs=1e-3)
            assert int(frame_str) == idx
            assert float(wheel_str) == pytest.approx(45.0 + idx * 1.5, abs=1e-2)
            assert float(speed_str) == pytest.approx(70.0 - idx * 2.0, abs=1e-2)

    def test_mismatched_frame_size_is_resized_and_context_manager_finalizes(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify mismatched frame sizes resize cleanly and context exit finalizes files.

        Description:
            Opens a recorder inside a ``with`` block, writes frames with a
            different resolution, simulates an exception, and verifies the
            recorded MP4 and CSV remain valid and readable.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.

        Returns:
            None.
        """
        with pytest.raises(RuntimeError, match="Simulated race abort"):
            with RaceRecorder(output_dir=tmp_path) as rec:
                paths = rec.start(
                    frame_width=160,
                    frame_height=120,
                    fps=30.0,
                    timestamp_tag="abort_test",
                )
                bigger = np.full((240, 320, 3), 120, dtype=np.uint8)
                for i in range(4):
                    assert rec.write_frame(
                        bigger,
                        bigger,
                        50.0,
                        40.0,
                        elapsed_time_sec=i * 0.033,
                    )
                raise RuntimeError("Simulated race abort")

        assert _count_video_frames(paths.raw_video_path) == 4
        assert _count_video_frames(paths.overlay_video_path) == 4
        with paths.telemetry_csv_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        assert len(rows) == 5

    def test_invalid_dimensions_raise_and_screenshot_saves_png(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify invalid frame size raises ValueError and save_screenshot writes a PNG.

        Description:
            Guards against zero/negative VideoWriter sizes and verifies the
            GUI screenshot utility saves a readable PNG image.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.

        Returns:
            None.
        """
        rec = RaceRecorder(output_dir=tmp_path)
        with pytest.raises(ValueError, match="positive"):
            rec.start(frame_width=0, frame_height=480)

        img = np.full((64, 96, 3), 200, dtype=np.uint8)
        shot_path = rec.save_screenshot(img, timestamp_tag="snap1")
        assert shot_path.exists()
        assert shot_path.name == "screenshot_snap1.png"
        loaded = cv2.imread(str(shot_path))
        assert loaded is not None and loaded.shape == (64, 96, 3)

    def test_rapid_consecutive_captures_avoid_filename_collisions(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify rapid same-second recordings and screenshots produce unique files.

        Description:
            Starts two sequential recording sessions and saves two screenshots
            within the same second without explicit tags, asserting no file is
            overwritten and all videos and CSVs remain valid.

        Args:
            tmp_path (Path): Pytest temporary directory fixture.

        Returns:
            None.
        """
        rec = RaceRecorder(output_dir=tmp_path)
        frame = np.full((120, 160, 3), 150, dtype=np.uint8)

        p1 = rec.start(frame_width=160, frame_height=120, fps=30.0)
        assert rec.write_frame(frame, frame, 50.0, 40.0)
        rec.stop()

        p2 = rec.start(frame_width=160, frame_height=120, fps=30.0)
        assert rec.write_frame(frame, frame, 55.0, 45.0)
        rec.stop()

        assert p1.telemetry_csv_path != p2.telemetry_csv_path
        assert p1.raw_video_path.exists() and p2.raw_video_path.exists()
        assert _count_video_frames(p1.raw_video_path) == 1
        assert _count_video_frames(p2.raw_video_path) == 1

        s1 = rec.save_screenshot(frame)
        s2 = rec.save_screenshot(frame)
        assert s1 != s2
        assert s1.exists() and s2.exists()

    def test_diagnostics_companion_csv_records_extended_lookahead_fields(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify companion diagnostics CSV logs e_near, e_far, bend_metric, confidence, and state.

        input: tmp_path (Path)
        output: None
        """
        rec = RaceRecorder(output_dir=tmp_path)
        frame = np.full((120, 160, 3), 140, dtype=np.uint8)
        paths = rec.start(frame_width=160, frame_height=120, fps=30.0, timestamp_tag="diag01")
        assert paths.diagnostics_csv_path is not None
        rec.write_frame(
            frame,
            frame,
            wheel_pct=62.5,
            speed_pct=55.0,
            elapsed_time_sec=0.033,
            e_near=0.12,
            e_far=0.48,
            bend_metric=0.41,
            confidence=0.91,
            drive_state=settings.SPEED_STATE_APPROACHING_TURN,
        )
        rec.stop()

        with paths.diagnostics_csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        assert tuple(rows[0]) == settings.RECORDER_DIAGNOSTICS_COLUMNS
        assert len(rows) == 2
        assert rows[1][6] == settings.SPEED_STATE_APPROACHING_TURN
        assert float(rows[1][2]) == pytest.approx(0.12, abs=1e-3)
        assert float(rows[1][3]) == pytest.approx(0.48, abs=1e-3)
        assert float(rows[1][4]) == pytest.approx(0.41, abs=1e-3)
        assert float(rows[1][5]) == pytest.approx(0.91, abs=1e-3)
