"""Synchronized race recording system for raw video, overlay video, and CSV telemetry.

Description:
    Implements ``RaceRecorder``, which captures three perfectly synchronized
    artifacts into ``recordings/`` on every recorded run:
      1. ``original_<timestamp>.mp4`` (unmodified source video)
      2. ``overlay_<timestamp>.mp4`` (Tesla-style AR annotated video)
      3. ``telemetry_<timestamp>.csv`` (exact columns: ``time,frame,wheel,speed``)
    Also provides a thread-safe PNG screenshot capture helper for the GUI.
"""

import csv
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import queue
import threading
from typing import IO, Optional, Tuple

import cv2
import numpy as np

from src.config import settings


@dataclass(frozen=True)
class RecordingSessionPaths:
    """Filesystem paths of all three synchronized artifacts for one race recording.

    Description:
        Returned when a recording session starts or stops so callers and GUI
        toasts can report exact saved locations.

    Args:
        raw_video_path (Path): Path to ``original_<timestamp>.mp4``.
        overlay_video_path (Path): Path to ``overlay_<timestamp>.mp4``.
        telemetry_csv_path (Path): Path to ``telemetry_<timestamp>.csv``.
        timestamp_tag (str): Shared timestamp suffix linking all three files.
    """

    raw_video_path: Path
    overlay_video_path: Path
    telemetry_csv_path: Path
    timestamp_tag: str
    diagnostics_csv_path: Optional[Path] = None


class RaceRecorder:
    """Thread-safe synchronized recorder for raw MP4, overlay MP4, and telemetry CSV.

    Description:
        Records frames at the original source video FPS and writes one CSV row
        per frame with exact columns ``time,frame,wheel,speed``. Safely flushes
        and closes all file handles upon ``stop()`` or context-manager exit.

    Args:
        output_dir (Path): Directory where recordings are stored (default ``recordings/``).
    """

    def __init__(self, output_dir: Path = settings.RECORDINGS_DIR) -> None:
        """Initialize recorder configuration in idle (not recording) state.

        Description:
            Stores destination directory and thread synchronization lock.

        Args:
            output_dir (Path): Target output directory for race recordings.

        Returns:
            None.
        """
        self._output_dir: Path = Path(output_dir)
        self._lock: threading.Lock = threading.Lock()
        self._is_recording: bool = False
        self._paths: Optional[RecordingSessionPaths] = None
        self._raw_writer: Optional[cv2.VideoWriter] = None
        self._overlay_writer: Optional[cv2.VideoWriter] = None
        self._csv_file: Optional[IO[str]] = None
        self._csv_writer: Optional[csv.writer] = None
        self._diag_file: Optional[IO[str]] = None
        self._diag_writer: Optional[csv.writer] = None
        self._frame_size: Optional[Tuple[int, int]] = None
        self._fps: float = settings.DEFAULT_VIDEO_FPS
        self._frame_count: int = 0
        self._rejected_frames: int = 0
        self._last_timestamp_sec: Optional[float] = None
        self._write_queue: Optional[queue.Queue[Optional[Tuple[np.ndarray, np.ndarray]]]] = None
        self._writer_thread: Optional[threading.Thread] = None

    @property
    def is_recording(self) -> bool:
        """Return True if a synchronized race recording session is currently active.

        Description:
            Thread-safely exposes recording state to GUI status badges.

        Args:
            None.

        Returns:
            bool: Active recording status.
        """
        with self._lock:
            return self._is_recording

    @property
    def frames_recorded(self) -> int:
        """Return number of synchronized frames written in the current/last session.

        Description:
            Allows telemetry indicators and unit tests to inspect frame counts.

        Args:
            None.

        Returns:
            int: Total recorded frames.
        """
        with self._lock:
            return self._frame_count

    @property
    def rejected_frames(self) -> int:
        """Return count of invalid or malformed frames safely skipped during recording.

        input: none
        output: integer count of rejected frames in the current/last session
        """
        with self._lock:
            return self._rejected_frames

    @property
    def session_paths(self) -> Optional[RecordingSessionPaths]:
        """Return paths of the active or most recently completed recording session.

        Description:
            Provides file locations for UI notifications and verification tests.

        Args:
            None.

        Returns:
            Optional[RecordingSessionPaths]: Artifact paths or None if never started.
        """
        with self._lock:
            return self._paths

    def start(
        self,
        frame_width: int,
        frame_height: int,
        fps: float = settings.DEFAULT_VIDEO_FPS,
        timestamp_tag: Optional[str] = None,
    ) -> RecordingSessionPaths:
        """Open raw MP4, overlay MP4, and telemetry CSV writers for a new session.

        Description:
            Creates ``output_dir`` if absent, initializes two ``cv2.VideoWriter``
            streams at ``fps`` and ``(frame_width, frame_height)``, and opens
            the CSV file writing exact header ``time,frame,wheel,speed``.

        Args:
            frame_width (int): Width of recorded video frames in pixels.
            frame_height (int): Height of recorded video frames in pixels.
            fps (float): Original source frame rate in frames per second.
            timestamp_tag (Optional[str]): Optional custom timestamp suffix
                (auto-generated via ``RECORDER_TIMESTAMP_FORMAT`` if omitted).

        Returns:
            RecordingSessionPaths: Paths of the three created output files.
        """
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError(
                f"Frame dimensions must be positive, got ({frame_width}, {frame_height})."
            )
        safe_fps = (
            float(fps)
            if isinstance(fps, (int, float)) and math.isfinite(float(fps)) and float(fps) > 0.0
            else settings.DEFAULT_VIDEO_FPS
        )

        with self._lock:
            if self._is_recording:
                self._close_locked()

            self._output_dir.mkdir(parents=True, exist_ok=True)
            tag = (
                timestamp_tag
                if timestamp_tag
                else self._unique_timestamp_tag(
                    prefix=settings.RECORDER_TELEMETRY_PREFIX,
                    suffix=".csv",
                )
            )
            raw_path = self._output_dir / f"{settings.RECORDER_RAW_PREFIX}_{tag}.mp4"
            overlay_path = self._output_dir / f"{settings.RECORDER_OVERLAY_PREFIX}_{tag}.mp4"
            csv_path = self._output_dir / f"{settings.RECORDER_TELEMETRY_PREFIX}_{tag}.csv"
            diag_path = self._output_dir / f"{settings.RECORDER_DIAGNOSTICS_PREFIX}_{tag}.csv"

            fourcc = cv2.VideoWriter_fourcc(*settings.RECORDER_VIDEO_FOURCC)
            raw_writer = cv2.VideoWriter(
                str(raw_path),
                fourcc,
                safe_fps,
                (frame_width, frame_height),
            )
            overlay_writer = cv2.VideoWriter(
                str(overlay_path),
                fourcc,
                safe_fps,
                (frame_width, frame_height),
            )
            if not raw_writer.isOpened() or not overlay_writer.isOpened():
                raw_writer.release()
                overlay_writer.release()
                raise RuntimeError(
                    f"Failed to open MP4 VideoWriter in {self._output_dir}."
                )

            try:
                csv_file = csv_path.open("w", newline="", encoding="utf-8")
                csv_writer = csv.writer(csv_file)
                csv_writer.writerow(settings.RECORDER_CSV_COLUMNS)
                csv_file.flush()
                diag_file = diag_path.open("w", newline="", encoding="utf-8")
                diag_writer = csv.writer(diag_file)
                diag_writer.writerow(settings.RECORDER_DIAGNOSTICS_COLUMNS)
                diag_file.flush()
            except OSError:
                raw_writer.release()
                overlay_writer.release()
                raise

            self._raw_writer = raw_writer
            self._overlay_writer = overlay_writer
            self._csv_file = csv_file
            self._csv_writer = csv_writer
            self._diag_file = diag_file
            self._diag_writer = diag_writer
            self._frame_size = (frame_width, frame_height)
            self._fps = safe_fps
            self._frame_count = 0
            self._rejected_frames = 0
            self._last_timestamp_sec = None
            write_q: queue.Queue[Optional[Tuple[np.ndarray, np.ndarray]]] = queue.Queue(
                maxsize=settings.RECORDER_QUEUE_MAX_FRAMES
            )
            writer_t = threading.Thread(
                target=self._writer_loop,
                args=(write_q, raw_writer, overlay_writer),
                name="RaceRecorderWriter",
                daemon=True,
            )
            writer_t.start()
            self._write_queue = write_q
            self._writer_thread = writer_t
            self._paths = RecordingSessionPaths(
                raw_video_path=raw_path,
                overlay_video_path=overlay_path,
                telemetry_csv_path=csv_path,
                timestamp_tag=tag,
                diagnostics_csv_path=diag_path,
            )
            self._is_recording = True
            return self._paths

    def write_frame(
        self,
        raw_frame_bgr: np.ndarray,
        overlay_frame_bgr: np.ndarray,
        wheel_pct: float,
        speed_pct: float,
        elapsed_time_sec: Optional[float] = None,
        e_near: float = 0.0,
        e_far: float = 0.0,
        bend_metric: float = 0.0,
        confidence: float = 1.0,
        drive_state: str = settings.SPEED_STATE_STRAIGHT,
    ) -> bool:
        """Write synchronized raw/overlay frames, telemetry CSV row, and diagnostics CSV row.

        input: raw_frame_bgr (np.ndarray), overlay_frame_bgr (np.ndarray), wheel_pct (float), speed_pct (float), elapsed_time_sec (Optional[float]), e_near (float), e_far (float), bend_metric (float), confidence (float), drive_state (str)
        output: True if frame and CSV rows were written, False when not recording
        """
        with self._lock:
            if (
                not self._is_recording
                or self._raw_writer is None
                or self._overlay_writer is None
                or self._csv_writer is None
                or self._frame_size is None
                or self._write_queue is None
            ):
                return False

            if (
                not self._is_valid_frame(raw_frame_bgr)
                or not self._is_valid_frame(overlay_frame_bgr)
            ):
                self._rejected_frames += 1
                return False

            raw_ready = self._ensure_frame_size(raw_frame_bgr, self._frame_size)
            overlay_ready = self._ensure_frame_size(overlay_frame_bgr, self._frame_size)

            frame_idx = self._frame_count
            default_ts = float(frame_idx) / self._fps
            if elapsed_time_sec is not None:
                timestamp_sec = self._sanitize_float(
                    elapsed_time_sec,
                    default=default_ts,
                    min_val=0.0,
                )
            else:
                timestamp_sec = default_ts
            if (
                self._last_timestamp_sec is not None
                and timestamp_sec < self._last_timestamp_sec
            ):
                timestamp_sec = self._last_timestamp_sec + (1.0 / self._fps)

            safe_wheel = self._sanitize_float(
                wheel_pct,
                default=settings.WHEEL_PERCENT_CENTER,
                min_val=settings.WHEEL_PERCENT_MIN,
                max_val=settings.WHEEL_PERCENT_MAX,
            )
            safe_speed = self._sanitize_float(
                speed_pct,
                default=settings.SPEED_PERCENT_MIN,
                min_val=settings.SPEED_PERCENT_MIN,
                max_val=settings.SPEED_PERCENT_MAX,
            )
            safe_e_near = self._sanitize_float(e_near, default=0.0)
            safe_e_far = self._sanitize_float(e_far, default=0.0)
            safe_bend = self._sanitize_float(bend_metric, default=0.0, min_val=0.0)
            safe_conf = self._sanitize_float(
                confidence,
                default=0.0,
                min_val=0.0,
                max_val=1.0,
            )

            try:
                self._write_queue.put_nowait((raw_ready.copy(), overlay_ready.copy()))
            except queue.Full:
                return False

            self._csv_writer.writerow(
                [
                    f"{timestamp_sec:.3f}",
                    frame_idx,
                    f"{safe_wheel:.2f}",
                    f"{safe_speed:.2f}",
                ]
            )
            if self._diag_writer is not None:
                self._diag_writer.writerow(
                    [
                        f"{timestamp_sec:.3f}",
                        frame_idx,
                        f"{safe_e_near:.4f}",
                        f"{safe_e_far:.4f}",
                        f"{safe_bend:.4f}",
                        f"{safe_conf:.4f}",
                        str(drive_state),
                        f"{safe_wheel:.2f}",
                        f"{safe_speed:.2f}",
                    ]
                )
            self._last_timestamp_sec = timestamp_sec
            self._frame_count += 1
            return True

    def stop(self) -> Optional[RecordingSessionPaths]:
        """Finalize MP4 containers, flush CSV telemetry, and stop recording.

        Description:
            Safe to call multiple times (idempotent). Returns paths of the
            saved artifacts so the caller can confirm completion.

        Args:
            None.

        Returns:
            Optional[RecordingSessionPaths]: Paths of saved files, or None.
        """
        with self._lock:
            paths = self._paths
            self._close_locked()
            return paths

    def save_screenshot(
        self,
        frame_bgr: np.ndarray,
        timestamp_tag: Optional[str] = None,
    ) -> Path:
        """Save a single annotated or raw frame as a PNG screenshot into output_dir.

        Description:
            Supports the Mission Control GUI's ``SCREENSHOT`` action cleanly.

        Args:
            frame_bgr (np.ndarray): BGR image to save.
            timestamp_tag (Optional[str]): Optional timestamp tag suffix.

        Returns:
            Path: Filesystem path of the saved PNG image.
        """
        if not self._is_valid_frame(frame_bgr):
            raise ValueError("Screenshot frame_bgr must be a non-empty 2D or 3D NumPy image array.")
        self._output_dir.mkdir(parents=True, exist_ok=True)
        tag = (
            timestamp_tag
            if timestamp_tag
            else self._unique_timestamp_tag(
                prefix=settings.RECORDER_SCREENSHOT_PREFIX,
                suffix=".png",
            )
        )
        out_path = self._output_dir / f"{settings.RECORDER_SCREENSHOT_PREFIX}_{tag}.png"
        ok = cv2.imwrite(str(out_path), frame_bgr)
        if not ok:
            raise RuntimeError(f"Failed to write screenshot to {out_path}.")
        return out_path

    def _unique_timestamp_tag(self, prefix: str, suffix: str) -> str:
        """Generate a timestamp tag guaranteed not to collide with existing files.

        Description:
            Uses ``RECORDER_TIMESTAMP_FORMAT`` and appends an incrementing numeric
            suffix only if a file with the same timestamp already exists inside
            ``self._output_dir`` (e.g., rapid consecutive captures within 1 s).

        Args:
            prefix (str): Artifact filename prefix (e.g. ``telemetry``).
            suffix (str): Artifact filename extension including dot (e.g. ``.csv``).

        Returns:
            str: Collision-free timestamp tag string.
        """
        base_tag = datetime.now().strftime(settings.RECORDER_TIMESTAMP_FORMAT)
        candidate = base_tag
        counter = 1
        while (self._output_dir / f"{prefix}_{candidate}{suffix}").exists():
            candidate = f"{base_tag}_{counter}"
            counter += 1
        return candidate

    @staticmethod
    def _writer_loop(
        write_queue: "queue.Queue[Optional[Tuple[np.ndarray, np.ndarray]]]",
        raw_writer: cv2.VideoWriter,
        overlay_writer: cv2.VideoWriter,
    ) -> None:
        """Consume queued raw/overlay frame pairs and encode them to MP4 off the UI thread.

        input: write_queue (Queue), raw_writer (cv2.VideoWriter), overlay_writer (cv2.VideoWriter)
        output: None
        """
        while True:
            item = write_queue.get()
            try:
                if item is None:
                    return
                raw_frame, overlay_frame = item
                raw_writer.write(raw_frame)
                overlay_writer.write(overlay_frame)
            finally:
                write_queue.task_done()

    def _close_locked(self) -> None:
        """Drain background writer queue, release VideoWriters, and close CSV files.

        input: none
        output: None
        """
        self._is_recording = False
        if self._write_queue is not None and self._writer_thread is not None:
            self._write_queue.put(None)
            self._writer_thread.join()
            self._write_queue = None
            self._writer_thread = None
        if self._raw_writer is not None:
            self._raw_writer.release()
            self._raw_writer = None
        if self._overlay_writer is not None:
            self._overlay_writer.release()
            self._overlay_writer = None
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
            finally:
                self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        if self._diag_file is not None:
            try:
                self._diag_file.flush()
            finally:
                self._diag_file.close()
            self._diag_file = None
            self._diag_writer = None

    @staticmethod
    def _is_valid_frame(frame: object) -> bool:
        """Return True when frame is a non-empty 2D or 3D NumPy image array.

        input: frame (object) candidate video frame
        output: True if valid 2D/3D non-empty ndarray, False otherwise
        """
        return (
            isinstance(frame, np.ndarray)
            and frame.size > 0
            and frame.ndim in (2, 3)
            and frame.shape[0] > 0
            and frame.shape[1] > 0
        )

    @staticmethod
    def _sanitize_float(
        value: float,
        default: float,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
    ) -> float:
        """Sanitize a telemetry float against NaN/Inf and enforce optional inclusive bounds.

        input: value (float), default (float), min_val (Optional[float]), max_val (Optional[float])
        output: finite bounded float value
        """
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return float(default)
        if not math.isfinite(numeric):
            numeric = float(default)
        if min_val is not None:
            numeric = max(float(min_val), numeric)
        if max_val is not None:
            numeric = min(float(max_val), numeric)
        return numeric

    @staticmethod
    def _ensure_frame_size(
        frame: np.ndarray,
        target_size: Tuple[int, int],
    ) -> np.ndarray:
        """Normalize dtype/channels and resize a frame to ``(width, height)`` if its shape differs.

        input: frame (np.ndarray), target_size (Tuple[int, int]) expected (width, height)
        output: 3-channel uint8 BGR ndarray guaranteed to match target_size
        """
        ready = frame
        if ready.dtype != np.uint8:
            clean = np.nan_to_num(
                ready,
                nan=0.0,
                posinf=float(settings.BINARY_MASK_MAX_VAL),
                neginf=0.0,
            )
            ready = np.clip(clean, 0.0, float(settings.BINARY_MASK_MAX_VAL)).astype(np.uint8)
        if ready.ndim == 2:
            ready = cv2.cvtColor(ready, cv2.COLOR_GRAY2BGR)
        elif ready.shape[2] > settings.BGR_CHANNEL_COUNT:
            ready = ready[:, :, : settings.BGR_CHANNEL_COUNT]
        target_w, target_h = target_size
        if ready.shape[1] == target_w and ready.shape[0] == target_h:
            return ready
        return cv2.resize(ready, (target_w, target_h), interpolation=cv2.INTER_AREA)

    def __enter__(self) -> "RaceRecorder":
        """Enter context manager returning the RaceRecorder instance.

        Description:
            Enables safe ``with RaceRecorder(...) as rec:`` resource scoping.

        Args:
            None.

        Returns:
            RaceRecorder: Active recorder object.
        """
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Guarantee all video and CSV handles close cleanly on context exit.

        Description:
            Flushes and finalizes MP4 files even if an exception interrupts a race.

        Args:
            exc_type (object): Exception class if raised.
            exc_val (object): Exception instance if raised.
            exc_tb (object): Traceback object if raised.

        Returns:
            None.
        """
        self.stop()
