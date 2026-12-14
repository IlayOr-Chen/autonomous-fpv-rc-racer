"""Zero-lag threaded RTSP frame grabber and controllable local video player.

Description:
    Provides ``LatestFrameGrabber``, a dedicated background-thread reader that
    continuously drains OpenCV/FFmpeg buffers so live RTSP consumers ALWAYS
    receive the freshest frame with zero queuing lag. Also provides
    ``VideoFilePlayer`` for local FPV videos in ``data/`` with Play, Pause,
    Loop, Step-Frame, and Replay controls.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional, Union

import cv2
import numpy as np

from src.config import settings


@dataclass(frozen=True)
class FramePacket:
    """Immutable container for a single acquired video frame and its metadata.

    Description:
        Bundles the BGR image array together with capture timestamp, monotonic
        frame counter, and reported stream FPS.

    Args:
        frame (np.ndarray): Captured BGR image array.
        timestamp (float): Capture timestamp in monotonic seconds.
        frame_id (int): Monotonically increasing frame sequence identifier.
        source_fps (float): Nominal source frame rate in FPS.
    """

    frame: np.ndarray
    timestamp: float
    frame_id: int
    source_fps: float
    frame_age_ms: float = 0.0
    is_stale: bool = False


CaptureFactory = Callable[[Union[str, int]], Any]


class LatestFrameGrabber:
    """Zero-lag background frame grabber for live RTSP and camera streams.

    Description:
        Continuously invokes ``cap.read()`` on a dedicated daemon thread and
        atomically overwrites a single latest-frame slot protected by a lock.
        Stale frames are intentionally discarded so downstream vision and
        control loops never lag behind real time.

    Args:
        source (Union[str, int]): RTSP URL (default ``DEFAULT_RTSP_URL``) or
            local camera index.
        capture_factory (Optional[CaptureFactory]): Optional factory creating
            an OpenCV ``VideoCapture``-compatible object (for unit tests).
        poll_sleep_sec (float): Brief yield sleep when capture returns no frame.
        reconnect_delay_sec (float): Delay before attempting stream reopen after
            a disconnect.
    """

    def __init__(
        self,
        source: Union[str, int] = settings.DEFAULT_RTSP_URL,
        capture_factory: Optional[CaptureFactory] = None,
        poll_sleep_sec: float = settings.FRAME_GRABBER_POLL_SLEEP_SEC,
        reconnect_delay_sec: float = settings.FRAME_GRABBER_RECONNECT_DELAY_SEC,
        rtsp_transport: str = settings.RTSP_DEFAULT_TRANSPORT,
    ) -> None:
        """Initialize grabber state without opening the video stream yet.

        input: source (Union[str, int]), capture_factory (Optional[CaptureFactory]), poll_sleep_sec (float), reconnect_delay_sec (float), rtsp_transport (str)
        output: None
        """
        self._source: Union[str, int] = source
        self._rtsp_transport: str = rtsp_transport.lower().strip()
        self._capture_factory: CaptureFactory = (
            capture_factory
            if capture_factory is not None
            else (lambda src: self._default_capture_factory(src, transport=self._rtsp_transport))
        )
        self._poll_sleep_sec: float = poll_sleep_sec
        self._reconnect_delay_sec: float = reconnect_delay_sec

        self._lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture: Optional[Any] = None

        self._latest_packet: Optional[FramePacket] = None
        self._unread_flag: bool = False
        self._frames_grabbed: int = 0
        self._dropped_frames: int = 0
        self._stale_frames_dropped: int = 0
        self._reconnect_attempts: int = 0
        self._last_error: Optional[str] = None
        self._source_fps: float = settings.DEFAULT_VIDEO_FPS
        self._last_capture_mono: Optional[float] = None
        self._capture_interval_ms: float = settings.MS_PER_SECOND / settings.DEFAULT_VIDEO_FPS
        self._is_running: bool = False
        self._is_opened: bool = False
        self._auto_reconnect: bool = True

    @staticmethod
    def _resolve_rtsp_option_candidates(transport: str) -> tuple[str, ...]:
        """Return ordered FFmpeg capture option strings with graceful basic fallbacks for the RTSP transport mode.

        input: transport (str) one of auto, tcp, or udp
        output: ordered tuple of OPENCV_FFMPEG_CAPTURE_OPTIONS strings to try
        """
        mode = transport.lower().strip()
        if mode == settings.RTSP_TRANSPORT_TCP:
            return (
                settings.RTSP_FFMPEG_TCP_OPTIONS,
                settings.RTSP_FFMPEG_TCP_BASIC_OPTIONS,
                settings.RTSP_FFMPEG_AUTO_OPTIONS,
            )
        if mode == settings.RTSP_TRANSPORT_UDP:
            return (
                settings.RTSP_FFMPEG_UDP_OPTIONS,
                settings.RTSP_FFMPEG_TCP_OPTIONS,
                settings.RTSP_FFMPEG_UDP_BASIC_OPTIONS,
                settings.RTSP_FFMPEG_TCP_BASIC_OPTIONS,
            )
        return (
            settings.RTSP_FFMPEG_AUTO_OPTIONS,
            settings.RTSP_FFMPEG_UDP_BASIC_OPTIONS,
            settings.RTSP_FFMPEG_TCP_OPTIONS,
        )

    @staticmethod
    def _default_capture_factory(
        source: Union[str, int],
        transport: str = settings.RTSP_DEFAULT_TRANSPORT,
    ) -> cv2.VideoCapture:
        """Create a low-latency OpenCV VideoCapture without forcing stalled UDP RTSP transport.

        input: source (Union[str, int]) RTSP URL or camera index, transport (str) RTSP transport preference
        output: configured cv2.VideoCapture with low-delay FFmpeg options and buffer size 1
        """
        is_rtsp = isinstance(source, str) and source.lower().startswith("rtsp://")
        params: list[int] = []
        if isinstance(source, str) and hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            open_ms = int(round(settings.FRAME_GRABBER_OPEN_TIMEOUT_SEC * settings.MS_PER_SECOND))
            read_ms = int(round(settings.FRAME_GRABBER_READ_TIMEOUT_SEC * settings.MS_PER_SECOND))
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                open_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                read_ms,
            ]

        if is_rtsp:
            # Configure OPENCV_FFMPEG_CAPTURE_OPTIONS strictly BEFORE creating VideoCapture
            for ffmpeg_opts in LatestFrameGrabber._resolve_rtsp_option_candidates(transport):
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = ffmpeg_opts
                try:
                    cap = (
                        cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
                        if params
                        else cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                    )
                except (TypeError, cv2.error):
                    cap = cv2.VideoCapture(source)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, settings.CAPTURE_BUFFER_SIZE)
                    return cap
                cap.release()
            cap = cv2.VideoCapture(source)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, settings.CAPTURE_BUFFER_SIZE)
            return cap

        if params:
            try:
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
            except (TypeError, cv2.error):
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, settings.CAPTURE_BUFFER_SIZE)
        return cap

    @property
    def is_running(self) -> bool:
        """Return True if the background grabber thread is active.

        Description:
            Thread-safely checks whether the grabber has been started.

        Args:
            None.

        Returns:
            bool: Active running state.
        """
        with self._lock:
            return self._is_running

    @property
    def is_opened(self) -> bool:
        """Return True if the underlying video capture handle is open.

        Description:
            Indicates live stream readiness to callers and GUI indicators.

        Args:
            None.

        Returns:
            bool: Capture open state.
        """
        with self._lock:
            return self._is_opened

    @property
    def frames_grabbed(self) -> int:
        """Return total frames read by the background thread since start.

        Description:
            Counts every successfully decoded frame regardless of whether the
            consumer read or skipped it.

        Args:
            None.

        Returns:
            int: Total captured frames.
        """
        with self._lock:
            return self._frames_grabbed

    @property
    def dropped_frames(self) -> int:
        """Return number of stale unread frames overwritten by fresher frames.

        Description:
            Measures zero-lag buffer draining activity when capture rate exceeds
            consumer processing rate.

        Args:
            None.

        Returns:
            int: Count of overwritten stale frames.
        """
        with self._lock:
            return self._dropped_frames

    @property
    def dropped_frames_count(self) -> int:
        """Return total overwritten unread frame count matching IsolatedStreamGrabber API.

        input: none
        output: integer count of dropped frames
        """
        return self.dropped_frames

    @property
    def capture_fps(self) -> float:
        """Return live smoothed capture frame rate computed from inter-frame arrival interval.

        input: none
        output: measured capture FPS float
        """
        with self._lock:
            interval = self._capture_interval_ms
        if interval <= settings.EPSILON_SAFE_DIV:
            return 0.0
        return settings.MS_PER_SECOND / interval

    @property
    def active_backend_label(self) -> str:
        """Return active OpenCV transport label for in-process grabber status reporting.

        input: none
        output: backend label string such as CV-UDP or CV-LOCAL
        """
        if isinstance(self._source, str) and self._source.lower().startswith("rtsp://"):
            return f"CV-{self._rtsp_transport.upper()}"
        return "CV-LOCAL"

    @property
    def stale_frames_dropped(self) -> int:
        """Return number of frames rejected by the freshness age gate.

        input: none
        output: integer count of frames dropped for exceeding max_frame_age_ms
        """
        with self._lock:
            return self._stale_frames_dropped

    @property
    def last_error(self) -> Optional[str]:
        """Return the most recent stream open/read error message, if any.

        Description:
            Allows GUI status banners to surface RTSP connectivity errors
            cleanly without blocking or crashing the UI thread.

        Args:
            None.

        Returns:
            Optional[str]: Human-readable error message or None when healthy.
        """
        with self._lock:
            return self._last_error

    @property
    def reconnect_attempts(self) -> int:
        """Return the count of automatic stream reconnect attempts performed.

        input: none
        output: reconnect cycle integer count
        """
        with self._lock:
            return self._reconnect_attempts

    @property
    def frame_age_ms(self) -> float:
        """Return real-time age in milliseconds of the currently buffered latest frame.

        input: none
        output: elapsed milliseconds since the newest frame was captured (0.0 if none)
        """
        with self._lock:
            if self._latest_packet is None:
                return 0.0
            ts = self._latest_packet.timestamp
        return max(0.0, (time.monotonic() - ts) * settings.MS_PER_SECOND)

    @property
    def capture_interval_ms(self) -> float:
        """Return smoothed inter-frame capture interval in milliseconds.

        input: none
        output: EMA-smoothed capture interval in milliseconds
        """
        with self._lock:
            return self._capture_interval_ms

    def start(self, blocking: bool = True) -> bool:
        """Open the capture stream and launch the latest-frame reader thread.

        Description:
            When ``blocking=True`` (default), opens the capture source
            synchronously and returns True only if the stream opened cleanly.
            When ``blocking=False``, returns immediately and opens/reconnects
            the RTSP stream inside the background daemon thread so GUI callers
            never freeze while waiting for WiFi hardware.

        Args:
            blocking (bool): If True, open capture synchronously before
                returning; if False, open asynchronously in background thread.

        Returns:
            bool: True if stream opened (blocking mode) or background thread
                launched (non-blocking mode); False if synchronous open failed.
        """
        with self._lock:
            if self._is_running:
                return self._is_opened if blocking else True

            self._latest_packet = None
            self._unread_flag = False
            self._frames_grabbed = 0
            self._dropped_frames = 0
            self._stale_frames_dropped = 0
            self._reconnect_attempts = 0
            self._last_error = None
            self._stop_event.clear()

        # Never hold self._lock while opening a potentially slow RTSP network stream
        opened_cap: Optional[Any] = None
        opened_fps: float = settings.DEFAULT_VIDEO_FPS
        err_msg: Optional[str] = None
        if blocking:
            opened_cap, opened_fps, err_msg = self._open_capture_unlocked()
            if opened_cap is None:
                with self._lock:
                    self._last_error = err_msg
                return False

        with self._lock:
            if self._is_running:
                if opened_cap is not None:
                    try:
                        opened_cap.release()
                    except Exception:
                        pass
                return self._is_opened if blocking else True

            if blocking:
                self._capture = opened_cap
                self._source_fps = opened_fps
                self._last_error = None
                self._is_opened = True
            else:
                self._capture = None
                self._is_opened = False

            self._is_running = True
            self._thread = threading.Thread(
                target=self._reader_loop,
                name="LatestFrameGrabber",
                daemon=True,
            )
            self._thread.start()
            return True

    def _open_capture_unlocked(self) -> tuple[Optional[Any], float, Optional[str]]:
        """Open the configured capture source and extract nominal FPS without locking.

        Description:
            Invokes ``self._capture_factory``, validates ``isOpened()``, safely
            releases failed handles, and returns ``(cap, fps, error_message)``
            so callers can commit shared fields strictly under ``self._lock``.

        Args:
            None.

        Returns:
            tuple[Optional[Any], float, Optional[str]]:
                ``(opened_capture_or_none, source_fps, error_or_none)``.
        """
        cap: Optional[Any] = None
        try:
            cap = self._capture_factory(self._source)
            opened = bool(cap is not None and cap.isOpened())
        except Exception as exc:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return (None, settings.DEFAULT_VIDEO_FPS, f"Capture open error: {exc}")

        if not opened:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return (None, settings.DEFAULT_VIDEO_FPS, f"Unable to open stream: {self._source}")

        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = reported_fps if reported_fps > 0.0 else settings.DEFAULT_VIDEO_FPS
        return (cap, fps, None)

    def read_latest(self, copy: bool = True) -> Optional[FramePacket]:
        """Return only the single newest available frame packet without blocking.

        Description:
            Acquires the state lock, clears the unread marker, and returns the
            freshest ``FramePacket`` (or None if no frame has arrived yet).

        Args:
            copy (bool): When True, returns an independent copy of the NumPy
                image buffer so downstream drawing never mutates shared state.

        Returns:
            Optional[FramePacket]: Most recent frame packet, or None.
        """
        with self._lock:
            if self._latest_packet is None:
                return None
            packet = self._latest_packet
            self._unread_flag = False

        age_ms = max(0.0, (time.monotonic() - packet.timestamp) * settings.MS_PER_SECOND)
        is_stale = age_ms > settings.MAX_FRESH_FRAME_AGE_MS
        return FramePacket(
            frame=packet.frame.copy() if copy else packet.frame,
            timestamp=packet.timestamp,
            frame_id=packet.frame_id,
            source_fps=packet.source_fps,
            frame_age_ms=age_ms,
            is_stale=is_stale,
        )

    def read_fresh(
        self,
        copy: bool = True,
        max_age_ms: float = settings.MAX_FRESH_FRAME_AGE_MS,
    ) -> Optional[FramePacket]:
        """Return the latest frame ONLY if its age is within the freshness gate.

        input: copy (bool), max_age_ms (float) maximum permitted frame age in milliseconds
        output: fresh FramePacket or None if unavailable or rejected as stale
        """
        pkt = self.read_latest(copy=copy)
        if pkt is None:
            return None
        if pkt.frame_age_ms > max_age_ms:
            with self._lock:
                self._stale_frames_dropped += 1
            return None
        return pkt

    def get_latest_frame(self, copy: bool = True) -> Optional[FramePacket]:
        """Return the newest buffered frame packet without blocking on capture I/O.

        input: copy (bool) whether to return an independent NumPy buffer copy
        output: latest FramePacket or None if no frame has been captured yet
        """
        return self.read_latest(copy=copy)

    def stop(self) -> None:
        """Stop the background grabber thread and release capture resources safely.

        Description:
            Signals thread termination, waits up to ``THREAD_JOIN_TIMEOUT_SEC``,
            and releases any remaining capture handle only when the reader
            thread is no longer alive (preventing concurrent C++ ``read()`` /
            ``release()`` races).

        Args:
            None.

        Returns:
            None.
        """
        self._stop_event.set()
        thread_to_join: Optional[threading.Thread] = None
        with self._lock:
            thread_to_join = self._thread
            self._thread = None

        thread_alive = False
        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=settings.THREAD_JOIN_TIMEOUT_SEC)
            thread_alive = thread_to_join.is_alive()

        with self._lock:
            if not thread_alive and self._capture is not None:
                try:
                    self._capture.release()
                except Exception:
                    pass
                self._capture = None
            self._is_running = False
            self._is_opened = False

    def _reader_loop(self) -> None:
        """Continuously grab frames, drop stale ones, and auto-reconnect on drop.

        Description:
            Owns the capture handle throughout its lifetime so ``cap.read()``
            and ``cap.release()`` execute strictly on this single thread.
            When the stream disconnects or fails to open in async mode, waits
            ``reconnect_delay_sec`` and retries cleanly until stopped.

        Args:
            None.

        Returns:
            None.
        """
        with self._lock:
            cap: Optional[Any] = self._capture

        consecutive_fails = 0
        try:
            while not self._stop_event.is_set():
                if cap is None:
                    opened_cap, opened_fps, err_msg = self._open_capture_unlocked()
                    with self._lock:
                        self._capture = opened_cap
                        self._is_opened = opened_cap is not None
                        if opened_cap is None:
                            self._reconnect_attempts += 1
                            self._last_error = err_msg
                        else:
                            self._source_fps = opened_fps
                            self._last_error = None
                    if opened_cap is None:
                        self._stop_event.wait(timeout=self._reconnect_delay_sec)
                        continue
                    cap = opened_cap
                    consecutive_fails = 0

                try:
                    if hasattr(cap, "grab") and hasattr(cap, "retrieve"):
                        grabbed = bool(cap.grab())
                        if grabbed:
                            ret, frame = cap.retrieve()
                        else:
                            ret, frame = False, None
                    else:
                        ret, frame = cap.read()
                except Exception as exc:
                    ret, frame = False, None
                    with self._lock:
                        self._last_error = f"Capture read error: {exc}"

                if not ret or frame is None:
                    consecutive_fails += 1
                    if (
                        self._auto_reconnect
                        and consecutive_fails >= settings.FRAME_GRABBER_MAX_CONSECUTIVE_FAILS
                    ):
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                        with self._lock:
                            self._capture = None
                            self._is_opened = False
                            self._reconnect_attempts += 1
                            self._last_error = (
                                f"Stream interrupted ({self._source}); reconnecting..."
                            )
                        self._stop_event.wait(timeout=self._reconnect_delay_sec)
                    else:
                        self._stop_event.wait(timeout=self._poll_sleep_sec)
                    continue

                consecutive_fails = 0
                now = time.monotonic()
                with self._lock:
                    if self._last_capture_mono is not None:
                        dt_ms = max(0.0, (now - self._last_capture_mono) * settings.MS_PER_SECOND)
                        alpha = settings.LIVE_LATENCY_EMA_ALPHA
                        self._capture_interval_ms = (
                            (1.0 - alpha) * self._capture_interval_ms + alpha * dt_ms
                        )
                    self._last_capture_mono = now
                    if self._unread_flag:
                        self._dropped_frames += 1
                    self._frames_grabbed += 1
                    self._latest_packet = FramePacket(
                        frame=frame,
                        timestamp=now,
                        frame_id=self._frames_grabbed,
                        source_fps=self._source_fps,
                        frame_age_ms=0.0,
                    )
                    self._unread_flag = True
                    self._is_opened = True
                    self._last_error = None
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._lock:
                if self._capture is cap:
                    self._capture = None
                self._is_opened = False
                self._is_running = False

    def __enter__(self) -> "LatestFrameGrabber":
        """Start the frame grabber on context entry.

        Description:
            Opens and launches the grabber inside a ``with`` block.

        Args:
            None.

        Returns:
            LatestFrameGrabber: Running grabber instance.
        """
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Stop the frame grabber safely on context exit.

        Description:
            Ensures background thread and camera handles are always released.

        Args:
            exc_type (Any): Exception class if raised.
            exc_val (Any): Exception value if raised.
            exc_tb (Any): Traceback if raised.

        Returns:
            None.
        """
        self.stop()


class VideoFilePlayer:
    """Controllable offline video player for recorded FPV clips in ``data/``.

    Description:
        Provides deterministic Play, Pause, Loop, Step-Frame, and Replay
        controls over local video files, returning ``FramePacket`` instances
        compatible with the exact same Vision + Control pipeline as live RTSP.

    Args:
        video_path (Union[str, Path]): Path to the local video file.
        loop (bool): Whether to automatically wrap back to frame 0 at EOF.
    """

    def __init__(
        self,
        video_path: Union[str, Path],
        loop: bool = True,
    ) -> None:
        """Initialize video player state for a local media path.

        Description:
            Stores path and playback flags without opening the file until
            ``open()`` is called.

        Args:
            video_path (Union[str, Path]): Path to local FPV video file.
            loop (bool): Enable continuous looping on end-of-file.

        Returns:
            None.
        """
        self._path: Path = Path(video_path)
        self._loop: bool = loop
        self._cap: Optional[cv2.VideoCapture] = None
        self._paused: bool = False
        self._source_fps: float = settings.DEFAULT_VIDEO_FPS
        self._total_frames: int = 0
        self._current_index: int = 0
        self._last_packet: Optional[FramePacket] = None

    @property
    def is_opened(self) -> bool:
        """Return True if the video file capture handle is open.

        Description:
            Reports open status for GUI validation.

        Args:
            None.

        Returns:
            bool: True when opened cleanly.
        """
        return self._cap is not None and bool(self._cap.isOpened())

    @property
    def is_paused(self) -> bool:
        """Return True if playback is currently paused.

        Description:
            Reports pause state for Play/Pause UI button synchronization.

        Args:
            None.

        Returns:
            bool: Current pause state.
        """
        return self._paused

    @property
    def loop(self) -> bool:
        """Return True if automatic end-of-file looping is enabled.

        Description:
            Reports current loop mode.

        Args:
            None.

        Returns:
            bool: Loop setting.
        """
        return self._loop

    @loop.setter
    def loop(self, enabled: bool) -> None:
        """Enable or disable automatic looping on end-of-file.

        Description:
            Updates loop preference dynamically from the GUI.

        Args:
            enabled (bool): New loop toggle state.

        Returns:
            None.
        """
        self._loop = bool(enabled)

    @property
    def source_fps(self) -> float:
        """Return the original video's frame rate in FPS.

        Description:
            Used by the GUI timer and RaceRecorder to preserve original FPS.

        Args:
            None.

        Returns:
            float: Video FPS.
        """
        return self._source_fps

    @property
    def total_frames(self) -> int:
        """Return total number of frames reported by the video container.

        Description:
            Useful for progress indicators and headless evaluation scripts.

        Args:
            None.

        Returns:
            int: Total frame count.
        """
        return self._total_frames

    @property
    def current_index(self) -> int:
        """Return the 1-based index of the most recently decoded frame.

        Description:
            Tracks current playback cursor position.

        Args:
            None.

        Returns:
            int: Current frame number.
        """
        return self._current_index

    def open(self) -> bool:
        """Open the video file and inspect FPS and total frame count.

        Description:
            Initializes OpenCV ``VideoCapture`` for the configured file path.

        Args:
            None.

        Returns:
            bool: True if opened successfully, False otherwise.
        """
        self.close()
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            cap.release()
            return False

        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._source_fps = (
            reported_fps if reported_fps > 0.0 else settings.DEFAULT_VIDEO_FPS
        )
        self._total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._current_index = 0
        self._paused = False
        self._last_packet = None
        self._cap = cap
        return True

    def play(self) -> None:
        """Resume continuous frame advancement.

        Description:
            Clears paused state so subsequent ``next_frame()`` calls advance.

        Args:
            None.

        Returns:
            None.
        """
        self._paused = False

    def pause(self) -> None:
        """Pause continuous frame advancement.

        Description:
            Holds playback on the current frame until resumed or stepped.

        Args:
            None.

        Returns:
            None.
        """
        self._paused = True

    def toggle_pause(self) -> bool:
        """Toggle between paused and playing states.

        Description:
            Convenience helper for GUI Play/Pause buttons.

        Args:
            None.

        Returns:
            bool: New paused state (True if now paused).
        """
        self._paused = not self._paused
        return self._paused

    def replay(self) -> None:
        """Seek back to frame 0 and resume playback from the beginning.

        Description:
            Resets playback position and unpauses for instant video replay.

        Args:
            None.

        Returns:
            None.
        """
        if self._cap is not None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._current_index = 0
        self._paused = False
        self._last_packet = None

    def step_frame(self) -> Optional[FramePacket]:
        """Advance exactly one frame while keeping playback paused.

        Description:
            Allows frame-by-frame inspection of lane tracking through tricky
            hairpins in the Mission Control GUI.

        Args:
            None.

        Returns:
            Optional[FramePacket]: Next decoded frame packet, or None at EOF.
        """
        self._paused = True
        return self._decode_one_frame()

    def next_frame(self) -> Optional[FramePacket]:
        """Return the next frame when playing, or hold the current frame if paused.

        Description:
            Drives periodic GUI video playback smoothly without duplicating
            decoding work while paused.

        Args:
            None.

        Returns:
            Optional[FramePacket]: Active or newly decoded ``FramePacket``.
        """
        if not self.is_opened:
            return None
        if self._paused and self._last_packet is not None:
            return self._last_packet
        return self._decode_one_frame()

    def close(self) -> None:
        """Release the underlying OpenCV video capture handle.

        Description:
            Frees file descriptors cleanly on source switch or exit.

        Args:
            None.

        Returns:
            None.
        """
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _decode_one_frame(self) -> Optional[FramePacket]:
        """Read one frame from disk, handling optional looping on EOF.

        Description:
            Internal helper shared by ``next_frame()`` and ``step_frame()``.

        Args:
            None.

        Returns:
            Optional[FramePacket]: Decoded frame packet, or None if finished.
        """
        if self._cap is None:
            return None

        ret, frame = self._cap.read()
        if not ret or frame is None:
            if self._loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._current_index = 0
                ret, frame = self._cap.read()
            if not ret or frame is None:
                return None

        self._current_index += 1
        packet = FramePacket(
            frame=frame,
            timestamp=time.monotonic(),
            frame_id=self._current_index,
            source_fps=self._source_fps,
        )
        self._last_packet = packet
        return packet
