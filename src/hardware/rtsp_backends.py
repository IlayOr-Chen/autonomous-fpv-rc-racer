"""Pluggable zero-buffer RTSP streaming backends (PyAV, FFmpeg pipe, and hardened OpenCV).

input: RTSP URL or camera source, requested backend ('auto'/'pyav'/'ffmpeg_pipe'/'opencv'), and transport ('udp'/'tcp'/'auto')
output: unified single-threaded low-delay stream reader with guaranteed clean subprocess/handle teardown
"""

from abc import ABC, abstractmethod
import atexit
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import weakref

import cv2
import numpy as np

try:
    import av
except ImportError:  # pragma: no cover - optional zero-buffer RTSP backend
    av = None

from src.config import settings
from src.hardware.frame_grabber import FramePacket, LatestFrameGrabber


def is_rtsp_source(source: Union[str, int]) -> bool:
    """Return True when the configured video source is an RTSP network stream URL.

    input: source (Union[str, int]) stream URL, file path, or camera index
    output: boolean indicating whether source begins with rtsp://
    """
    return isinstance(source, str) and source.lower().strip().startswith("rtsp://")


def is_pyav_available() -> bool:
    """Check whether the PyAV (av) library is importable in the active Python environment.

    input: none
    output: True when PyAV is installed and importable
    """
    return importlib.util.find_spec("av") is not None


def _find_ffmpeg_binary() -> Optional[str]:
    """Locate the ffmpeg executable on PATH or standard Windows WinGet installation paths.

    input: none
    output: absolute path string to ffmpeg executable, or None if unavailable
    """
    found = shutil.which("ffmpeg")
    if found:
        return found
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        winget_root = Path(local_app_data) / "Microsoft" / "WinGet"
        link_exe = winget_root / "Links" / "ffmpeg.exe"
        if link_exe.is_file():
            return str(link_exe)
        pkg_root = winget_root / "Packages"
        if pkg_root.is_dir():
            for match in pkg_root.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"):
                if match.is_file():
                    return str(match)
    return None


def is_ffmpeg_cli_available() -> bool:
    """Check whether a standalone ffmpeg executable is reachable on PATH or WinGet packages.

    input: none
    output: True when ffmpeg binary is available
    """
    return _find_ffmpeg_binary() is not None


def resolve_rtsp_backend(
    requested: str,
    source: Union[str, int],
) -> Tuple[str, str]:
    """Select the lowest-latency available RTSP capture backend with safe automatic fallback.

    input: requested (str) one of auto/pyav/ffmpeg_pipe/opencv, source (Union[str, int]) stream source
    output: tuple of (effective_backend_key, short_display_tag)
    """
    mode = (requested or settings.RTSP_DEFAULT_BACKEND).lower().strip()
    if mode not in settings.VALID_RTSP_BACKENDS:
        mode = settings.RTSP_BACKEND_AUTO

    # Non-RTSP local files and webcams always use OpenCV cleanly
    if not is_rtsp_source(source):
        return (settings.RTSP_BACKEND_OPENCV, "CV")

    pyav_ok = is_pyav_available()
    ffmpeg_ok = is_ffmpeg_cli_available()

    if mode == settings.RTSP_BACKEND_AUTO:
        if pyav_ok:
            return (settings.RTSP_BACKEND_PYAV, "PYAV")
        if ffmpeg_ok:
            return (settings.RTSP_BACKEND_FFMPEG_PIPE, "FFMPEG")
        return (settings.RTSP_BACKEND_OPENCV, "CV")

    if mode == settings.RTSP_BACKEND_PYAV:
        if pyav_ok:
            return (settings.RTSP_BACKEND_PYAV, "PYAV")
        if ffmpeg_ok:
            return (settings.RTSP_BACKEND_FFMPEG_PIPE, "FFMPEG")
        return (settings.RTSP_BACKEND_OPENCV, "CV")

    if mode == settings.RTSP_BACKEND_FFMPEG_PIPE:
        if ffmpeg_ok:
            return (settings.RTSP_BACKEND_FFMPEG_PIPE, "FFMPEG")
        if pyav_ok:
            return (settings.RTSP_BACKEND_PYAV, "PYAV")
        return (settings.RTSP_BACKEND_OPENCV, "CV")

    return (settings.RTSP_BACKEND_OPENCV, "CV")


def build_ffmpeg_pipe_command(
    url: str,
    transport: str,
    width: int = settings.RTSP_FFMPEG_PIPE_DEFAULT_WIDTH,
    height: int = settings.RTSP_FFMPEG_PIPE_DEFAULT_HEIGHT,
) -> List[str]:
    """Build a single-threaded zero-delay FFmpeg subprocess command outputting raw YUV420p frames.

    input: url (str) RTSP URL, transport (str) udp or tcp, width (int) target frame width, height (int) target frame height
    output: list of CLI tokens suitable for subprocess.Popen
    """
    norm_transport = (
        settings.RTSP_TRANSPORT_TCP
        if transport.lower().strip() == settings.RTSP_TRANSPORT_TCP
        else settings.RTSP_TRANSPORT_UDP
    )
    even_w = max(2, int(width) & ~1)
    even_h = max(2, int(height) & ~1)
    ffmpeg_bin = _find_ffmpeg_binary() or "ffmpeg"
    return [
        ffmpeg_bin,
        "-nostats",
        "-loglevel",
        settings.RTSP_FFMPEG_PIPE_LOGLEVEL,
        "-fflags",
        settings.RTSP_FFMPEG_PIPE_FFLAGS,
        "-flags",
        "low_delay",
        "-rtsp_transport",
        norm_transport,
        "-reorder_queue_size",
        "0",
        "-max_delay",
        "0",
        "-probesize",
        str(settings.RTSP_FFMPEG_PIPE_PROBESIZE_BYTES),
        "-analyzeduration",
        str(settings.RTSP_FFMPEG_PIPE_ANALYZEDURATION_US),
        "-threads",
        str(settings.RTSP_PYAV_THREAD_COUNT),
        "-i",
        url,
        "-an",
        "-sn",
        "-dn",
        "-fps_mode",
        settings.RTSP_FFMPEG_PIPE_FPS_MODE,
        "-f",
        "rawvideo",
        "-pix_fmt",
        settings.RTSP_FFMPEG_PIPE_PIX_FMT,
        "-s",
        f"{even_w}x{even_h}",
        "-flush_packets",
        str(settings.RTSP_FFMPEG_PIPE_FLUSH_PACKETS),
        "pipe:1",
    ]


class ZeroLagStreamReader(ABC):
    """Abstract base interface for zero-buffer RTSP and video stream readers.

    input: none
    output: unified stream reader interface exposing read_frame, release, source_fps, and backend_label
    """

    @property
    @abstractmethod
    def is_opened(self) -> bool:
        """Return True when the underlying stream is currently open and readable.

        input: none
        output: boolean open state
        """

    @property
    @abstractmethod
    def source_fps(self) -> float:
        """Return nominal stream frame rate in FPS.

        input: none
        output: positive float FPS estimate
        """

    @property
    @abstractmethod
    def backend_label(self) -> str:
        """Return concise active backend/transport label such as PYAV-UDP or CV-UDP.

        input: none
        output: uppercase label string
        """

    @abstractmethod
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read and decode the freshest available BGR frame with minimal latency.

        input: none
        output: tuple of (success_bool, bgr_ndarray_or_None)
        """

    @abstractmethod
    def release(self) -> None:
        """Release all network handles, decoders, or child subprocesses cleanly.

        input: none
        output: None
        """


class PyAVZeroLagStream(ZeroLagStreamReader):
    """Single-threaded PyAV RTSP decoder bypassing OpenCV's internal multi-frame H.264 buffer.

    input: url (str) RTSP URL, transport (str) udp/tcp/auto
    output: opened PyAVZeroLagStream with thread_count=1 and zero-buffer demuxer options
    """

    def __init__(self, url: str, transport: str = settings.RTSP_DEFAULT_TRANSPORT) -> None:
        """Open an RTSP stream with PyAV configured for single-threaded zero-delay decoding.

        input: url (str) RTSP stream URL, transport (str) preferred transport mode
        output: None
        """
        self._container: Optional[Any] = None
        self._stream: Optional[Any] = None
        self._frame_iter: Optional[Any] = None
        self._source_fps: float = settings.DEFAULT_VIDEO_FPS
        self._backend_label: str = f"PYAV-{transport.upper()}"
        self._opened: bool = False

        if av is None:
            raise RuntimeError("PyAV (av) package is not installed.")

        transports = (
            [settings.RTSP_TRANSPORT_TCP, settings.RTSP_TRANSPORT_UDP]
            if transport.lower().strip() == settings.RTSP_TRANSPORT_TCP
            else [settings.RTSP_TRANSPORT_UDP, settings.RTSP_TRANSPORT_TCP]
        )
        for tr in transports:
            opts: Dict[str, str] = {
                "rtsp_transport": tr,
                "fflags": "nobuffer",
                "flags": "low_delay",
                "probesize": "32",
                "analyzeduration": "0",
                "reorder_queue_size": "0",
                "max_delay": "0",
                "buffer_size": str(settings.RTSP_SOCKET_BUFFER_SIZE_BYTES),
            }
            container: Optional[Any] = None
            try:
                container = av.open(
                    url,
                    options=opts,
                    timeout=(
                        settings.RTSP_PYAV_OPEN_TIMEOUT_SEC,
                        settings.RTSP_PYAV_READ_TIMEOUT_SEC,
                    ),
                )
                video_stream = container.streams.video[0]
                # Critical: single-threaded decode eliminates 8-16 frame H.264 thread queue lag
                video_stream.thread_count = settings.RTSP_PYAV_THREAD_COUNT
                video_stream.thread_type = "NONE"
                fps_rate = video_stream.average_rate or video_stream.guessed_rate
                if fps_rate is not None and float(fps_rate) > 0.0:
                    self._source_fps = float(fps_rate)
                self._container = container
                self._stream = video_stream
                self._frame_iter = container.decode(video_stream)
                self._backend_label = f"PYAV-{tr.upper()}"
                self._opened = True
                return
            except Exception:
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass

    @property
    def is_opened(self) -> bool:
        """Return True while the PyAV container and video decoder are active.

        input: none
        output: boolean open flag
        """
        return self._opened and self._container is not None

    @property
    def source_fps(self) -> float:
        """Return reported stream FPS from the PyAV video stream header.

        input: none
        output: stream FPS float
        """
        return self._source_fps

    @property
    def backend_label(self) -> str:
        """Return active PyAV transport tag (e.g., PYAV-UDP or PYAV-TCP).

        input: none
        output: backend label string
        """
        return self._backend_label

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Decode and return the next single-threaded BGR24 frame from the PyAV container.

        input: none
        output: tuple of (success_bool, bgr_ndarray_or_None)
        """
        if not self._opened or self._frame_iter is None:
            return (False, None)
        try:
            av_frame = next(self._frame_iter)
            bgr = av_frame.to_ndarray(format="bgr24")
            return (True, bgr)
        except Exception:
            self._opened = False
            return (False, None)

    def release(self) -> None:
        """Close the PyAV container and free decoder resources cleanly.

        input: none
        output: None
        """
        self._opened = False
        self._frame_iter = None
        self._stream = None
        container = self._container
        self._container = None
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


class FFmpegPipeZeroLagStream(ZeroLagStreamReader):
    """Direct single-threaded FFmpeg subprocess YUV420p pipe reader using pre-allocated readinto buffers.

    input: url (str) RTSP URL, transport (str) udp/tcp, width (int), height (int)
    output: opened FFmpegPipeZeroLagStream reading raw YUV420p frames from pipe:1 with half IPC bandwidth
    """

    def __init__(
        self,
        url: str,
        transport: str = settings.RTSP_DEFAULT_TRANSPORT,
        width: int = settings.RTSP_FFMPEG_PIPE_DEFAULT_WIDTH,
        height: int = settings.RTSP_FFMPEG_PIPE_DEFAULT_HEIGHT,
    ) -> None:
        """Launch a single-threaded low-delay ffmpeg subprocess streaming raw YUV420p pixels.

        input: url (str), transport (str), width (int), height (int)
        output: None
        """
        self._width: int = max(2, int(width) & ~1)
        self._height: int = max(2, int(height) & ~1)
        self._yuv_rows: int = (
            self._height * settings.RTSP_YUV420_NUMERATOR
        ) // settings.RTSP_YUV420_DENOMINATOR
        self._frame_bytes: int = self._width * self._yuv_rows
        self._yuv_bufs: Tuple[bytearray, ...] = tuple(
            bytearray(self._frame_bytes)
            for _ in range(settings.RTSP_FFMPEG_PIPE_DOUBLE_BUFFERS)
        )
        self._yuv_mvs: Tuple[memoryview, ...] = tuple(memoryview(buf) for buf in self._yuv_bufs)
        self._yuv_views: Tuple[np.ndarray, ...] = tuple(
            np.frombuffer(buf, dtype=np.uint8).reshape((self._yuv_rows, self._width))
            for buf in self._yuv_bufs
        )
        self._buf_idx: int = 0
        self._yuv_buf: bytearray = self._yuv_bufs[0]
        self._yuv_mv: memoryview = self._yuv_mvs[0]
        self._yuv_view: np.ndarray = self._yuv_views[0]
        self._source_fps: float = settings.DEFAULT_VIDEO_FPS
        norm_tr = (
            settings.RTSP_TRANSPORT_TCP
            if transport.lower().strip() == settings.RTSP_TRANSPORT_TCP
            else settings.RTSP_TRANSPORT_UDP
        )
        self._backend_label: str = f"FFMPEG-{norm_tr.upper()}"
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._opened: bool = False
        self._last_error: Optional[str] = None

        if not is_ffmpeg_cli_available():
            self._last_error = "ffmpeg executable not found on PATH or WinGet packages"
            return

        cmd = build_ffmpeg_pipe_command(
            url=url,
            transport=norm_tr,
            width=self._width,
            height=self._height,
        )
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=settings.RTSP_FFMPEG_PIPE_BUFSIZE,
            )
            self._opened = self._proc.poll() is None and self._proc.stdout is not None
        except Exception as exc:
            self._last_error = f"FFmpeg subprocess launch error: {exc}"
            self.release()

    @property
    def is_opened(self) -> bool:
        """Return True while the ffmpeg subprocess is running and stdout pipe is open.

        input: none
        output: boolean active flag
        """
        return bool(
            self._opened
            and self._proc is not None
            and self._proc.poll() is None
            and self._proc.stdout is not None
        )

    @property
    def source_fps(self) -> float:
        """Return nominal FPS for the raw FFmpeg video pipe.

        input: none
        output: FPS float
        """
        return self._source_fps

    @property
    def backend_label(self) -> str:
        """Return active FFmpeg pipe tag (e.g., FFMPEG-UDP or FFMPEG-TCP).

        input: none
        output: backend label string
        """
        return self._backend_label

    @property
    def last_y_plane(self) -> np.ndarray:
        """Return direct zero-copy grayscale luminance (Y-plane) view of the latest decoded YUV420p frame.

        input: none
        output: 2D uint8 numpy array view of shape (height, width)
        """
        return self._yuv_view[: self._height, :]

    @staticmethod
    def _read_exact(stream: Any, target_mv: memoryview) -> bool:
        """Fill target_mv completely from a binary pipe handling partial Windows pipe chunks cleanly.

        input: stream (Any binary reader supporting readinto or read), target_mv (memoryview)
        output: True if all bytes were read cleanly, False on EOF or pipe error
        """
        total = len(target_mv)
        offset = 0
        if hasattr(stream, "readinto"):
            while offset < total:
                n_read = stream.readinto(target_mv[offset:])
                if not n_read:
                    return False
                offset += int(n_read)
            return True
        while offset < total:
            chunk = stream.read(total - offset)
            if not chunk:
                return False
            end = offset + len(chunk)
            target_mv[offset:end] = chunk
            offset = end
        return True

    @classmethod
    def _read_exact_into(cls, stream: Any, target_mv: memoryview) -> bool:
        """Alias for partial-read-safe _read_exact into a pre-allocated memoryview buffer.

        input: stream (Any binary reader supporting readinto or read), target_mv (memoryview)
        output: True if all bytes were read cleanly, False on EOF or pipe error
        """
        return cls._read_exact(stream, target_mv)

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read one exact YUV420p frame into the active double buffer and convert cleanly to BGR.

        input: none
        output: tuple of (success_bool, bgr_ndarray_or_None)
        """
        if not self.is_opened or self._proc is None or self._proc.stdout is None:
            return (False, None)
        try:
            if hasattr(self, "_yuv_mvs") and self._yuv_mvs:
                self._buf_idx = (self._buf_idx + 1) % len(self._yuv_mvs)
                self._yuv_buf = self._yuv_bufs[self._buf_idx]
                self._yuv_mv = self._yuv_mvs[self._buf_idx]
                self._yuv_view = self._yuv_views[self._buf_idx]
            if not self._read_exact(self._proc.stdout, self._yuv_mv):
                self._opened = False
                return (False, None)
            bgr = cv2.cvtColor(self._yuv_view, cv2.COLOR_YUV2BGR_I420)
            return (True, bgr)
        except Exception:
            self._opened = False
            return (False, None)

    def release(self) -> None:
        """Terminate and reap the ffmpeg child subprocess cleanly with zero zombie processes.

        input: none
        output: None
        """
        self._opened = False
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=settings.RTSP_FFMPEG_PIPE_STOP_TIMEOUT_SEC)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=settings.RTSP_FFMPEG_PIPE_STOP_TIMEOUT_SEC)
                except Exception:
                    pass


class OpenCVZeroLagStream(ZeroLagStreamReader):
    """Hardened OpenCV VideoCapture wrapper with rapid grab() burst draining.

    input: source (Union[str, int]), transport (str) preferred RTSP transport
    output: opened OpenCVZeroLagStream draining socket-queued packets before retrieve()
    """

    def __init__(
        self,
        source: Union[str, int],
        transport: str = settings.RTSP_DEFAULT_TRANSPORT,
    ) -> None:
        """Open a hardened low-delay OpenCV VideoCapture for RTSP, camera, or local video.

        input: source (Union[str, int]), transport (str)
        output: None
        """
        self._is_rtsp: bool = is_rtsp_source(source)
        self._cap: Optional[cv2.VideoCapture] = LatestFrameGrabber._default_capture_factory(
            source,
            transport=transport,
        )
        self._opened: bool = bool(self._cap is not None and self._cap.isOpened())
        reported = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0) if self._opened and self._cap is not None else 0.0
        self._source_fps: float = reported if reported > 0.0 else settings.DEFAULT_VIDEO_FPS
        self._backend_label: str = (
            f"CV-{transport.upper()}" if self._is_rtsp else "CV-LOCAL"
        )
        if not self._opened and self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_opened(self) -> bool:
        """Return True when the underlying cv2.VideoCapture is open.

        input: none
        output: boolean open flag
        """
        return self._opened and self._cap is not None and bool(self._cap.isOpened())

    @property
    def source_fps(self) -> float:
        """Return reported FPS from cv2.VideoCapture.

        input: none
        output: FPS float
        """
        return self._source_fps

    @property
    def backend_label(self) -> str:
        """Return active OpenCV backend tag (e.g., CV-UDP, CV-TCP, or CV-LOCAL).

        input: none
        output: backend label string
        """
        return self._backend_label

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Drain socket-queued RTSP packets via rapid grab() before decoding only the newest frame.

        input: none
        output: tuple of (success_bool, bgr_ndarray_or_None)
        """
        cap = self._cap
        if cap is None or not self._opened:
            return (False, None)
        if not (hasattr(cap, "grab") and hasattr(cap, "retrieve")):
            ret, frame = cap.read()
            return (bool(ret), frame)

        t0 = time.perf_counter()
        if not bool(cap.grab()):
            return (False, None)
        elapsed_ms = (time.perf_counter() - t0) * settings.MS_PER_SECOND

        # Drain queued RTSP frames only on live network streams (never skip local file frames)
        if self._is_rtsp:
            drain_count = 0
            while (
                elapsed_ms < settings.RTSP_DRAIN_FAST_GRAB_MS
                and drain_count < settings.RTSP_MAX_DRAIN_GRABS
            ):
                t_next = time.perf_counter()
                if not bool(cap.grab()):
                    break
                elapsed_ms = (time.perf_counter() - t_next) * settings.MS_PER_SECOND
                drain_count += 1

        ret, frame = cap.retrieve()
        return (bool(ret), frame)

    def release(self) -> None:
        """Release the underlying cv2.VideoCapture handle cleanly.

        input: none
        output: None
        """
        self._opened = False
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def open_zero_lag_stream(
    source: Union[str, int],
    backend: str = settings.RTSP_DEFAULT_BACKEND,
    transport: str = settings.RTSP_DEFAULT_TRANSPORT,
) -> Optional[ZeroLagStreamReader]:
    """Open the highest-priority available zero-lag stream backend with automatic OpenCV fallback.

    input: source (Union[str, int]), backend (str) auto/pyav/ffmpeg_pipe/opencv, transport (str) udp/tcp/auto
    output: opened ZeroLagStreamReader or None if all backends failed to connect
    """
    effective_backend, _ = resolve_rtsp_backend(backend, source)

    if effective_backend == settings.RTSP_BACKEND_PYAV and is_rtsp_source(source):
        pyav_reader = PyAVZeroLagStream(str(source), transport=transport)
        if pyav_reader.is_opened:
            return pyav_reader
        pyav_reader.release()

    if effective_backend == settings.RTSP_BACKEND_FFMPEG_PIPE and is_rtsp_source(source):
        pipe_reader = FFmpegPipeZeroLagStream(str(source), transport=transport)
        if pipe_reader.is_opened:
            return pipe_reader
        pipe_reader.release()

    cv_reader = OpenCVZeroLagStream(source, transport=transport)
    if cv_reader.is_opened:
        return cv_reader
    cv_reader.release()
    return None


StreamReaderFactory = Callable[[str, str, int, int], ZeroLagStreamReader]


class DirectFFmpegStreamGrabber:
    """Direct FFmpeg subprocess grabber with a single latest-frame slot (queue size = 0) and zero double-IPC.

    input: source (str) RTSP URL, rtsp_transport (str), max_frame_age_ms (float), reconnect_delay_sec (float), width (int), height (int), reader_factory (Optional[StreamReaderFactory])
    output: initialized DirectFFmpegStreamGrabber exposing non-blocking latest-frame reads and dropped count
    """

    def __init__(
        self,
        source: str = settings.DEFAULT_RTSP_URL,
        rtsp_transport: str = settings.RTSP_DEFAULT_TRANSPORT,
        max_frame_age_ms: float = settings.MAX_FRESH_FRAME_AGE_MS,
        reconnect_delay_sec: float = settings.FRAME_GRABBER_RECONNECT_DELAY_SEC,
        width: int = settings.RTSP_FFMPEG_PIPE_DEFAULT_WIDTH,
        height: int = settings.RTSP_FFMPEG_PIPE_DEFAULT_HEIGHT,
        reader_factory: Optional[StreamReaderFactory] = None,
    ) -> None:
        """Initialize direct FFmpeg reader thread state and single latest-frame overwrite slot.

        input: source (str), rtsp_transport (str), max_frame_age_ms (float), reconnect_delay_sec (float), width (int), height (int), reader_factory (Optional[StreamReaderFactory])
        output: None
        """
        self._source: str = str(source)
        self._rtsp_transport: str = (
            rtsp_transport.lower().strip()
            if rtsp_transport
            else settings.RTSP_DEFAULT_TRANSPORT
        )
        self._max_frame_age_ms: float = max(0.0, float(max_frame_age_ms))
        self._reconnect_delay_sec: float = max(0.0, float(reconnect_delay_sec))
        self._width: int = max(2, int(width) & ~1)
        self._height: int = max(2, int(height) & ~1)
        self._reader_factory: StreamReaderFactory = (
            reader_factory
            if reader_factory is not None
            else (lambda url, tr, w, h: FFmpegPipeZeroLagStream(url=url, transport=tr, width=w, height=h))
        )

        self._lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active_reader: Optional[ZeroLagStreamReader] = None
        self._atexit_cb: Optional[Callable[[], None]] = None

        # Single latest-frame overwrite slot (queue size = 0)
        self._latest_packet: Optional[FramePacket] = None
        self._unread: bool = False
        self._frame_id: int = 0
        self._dropped_frames: int = 0
        self._stale_frames_dropped: int = 0
        self._capture_fps: float = 0.0
        self._last_frame_mono: Optional[float] = None
        self._reconnect_attempts: int = 0
        self._is_running: bool = False
        self._is_opened: bool = False
        self._last_error: Optional[str] = None
        norm_tr = (
            settings.RTSP_TRANSPORT_TCP
            if self._rtsp_transport == settings.RTSP_TRANSPORT_TCP
            else settings.RTSP_TRANSPORT_UDP
        )
        self._active_backend_label: str = f"FFMPEG-{norm_tr.upper()}"

    @property
    def is_running(self) -> bool:
        """Return True while the direct FFmpeg reader thread is running.

        input: none
        output: boolean active running flag
        """
        with self._lock:
            return self._is_running

    @property
    def is_opened(self) -> bool:
        """Return True once the direct FFmpeg pipe stream is open and producing frames.

        input: none
        output: boolean open status
        """
        with self._lock:
            return self._is_opened

    @property
    def last_error(self) -> Optional[str]:
        """Return latest stream/subprocess error message, or None when healthy.

        input: none
        output: Optional[str] error string
        """
        with self._lock:
            return self._last_error

    @property
    def frames_grabbed(self) -> int:
        """Return total decoded frames published into the single latest-frame slot.

        input: none
        output: integer frame count
        """
        with self._lock:
            return self._frame_id

    @property
    def dropped_frames(self) -> int:
        """Return total unread frames overwritten in the single-slot zero-queue buffer.

        input: none
        output: integer dropped frame count
        """
        with self._lock:
            return self._dropped_frames

    @property
    def dropped_frames_count(self) -> int:
        """Alias returning total unread frames overwritten in the single-slot zero-queue buffer.

        input: none
        output: integer dropped frame count
        """
        return self.dropped_frames

    @property
    def capture_fps(self) -> float:
        """Return smoothed live capture FPS measured directly in the FFmpeg pipe reader thread.

        input: none
        output: positive float FPS estimate (0.0 until frames arrive)
        """
        with self._lock:
            return self._capture_fps

    @property
    def active_backend_label(self) -> str:
        """Return concise active backend/transport tag (FFMPEG-UDP or FFMPEG-TCP).

        input: none
        output: uppercase backend label string
        """
        with self._lock:
            return self._active_backend_label

    @property
    def stale_frames_dropped(self) -> int:
        """Return total frames rejected by the freshness age gate.

        input: none
        output: integer stale frame count
        """
        with self._lock:
            return self._stale_frames_dropped

    @property
    def reconnect_attempts(self) -> int:
        """Return number of FFmpeg reconnect/transport fallback attempts performed.

        input: none
        output: integer reconnect count
        """
        with self._lock:
            return self._reconnect_attempts

    @property
    def frame_age_ms(self) -> float:
        """Return internal age in milliseconds of the single latest-frame slot.

        input: none
        output: elapsed milliseconds since frame arrival (0.0 if no frame yet)
        """
        with self._lock:
            pkt = self._latest_packet
        if pkt is None:
            return 0.0
        return max(0.0, (time.perf_counter() - pkt.timestamp) * settings.MS_PER_SECOND)

    def publish_frame(
        self,
        frame: np.ndarray,
        capture_mono: Optional[float] = None,
        source_fps: float = settings.DEFAULT_VIDEO_FPS,
    ) -> int:
        """Atomically overwrite the single latest-frame slot (queue size = 0) and track dropped overwrites.

        input: frame (np.ndarray BGR image), capture_mono (Optional[float]), source_fps (float)
        output: new monotonic integer frame_id assigned to this frame
        """
        now_mono = time.perf_counter() if capture_mono is None else float(capture_mono)
        with self._lock:
            if self._unread:
                self._dropped_frames += 1
            if self._last_frame_mono is not None:
                dt_cap = now_mono - self._last_frame_mono
                if dt_cap > settings.EPSILON_SAFE_DIV:
                    inst_fps = 1.0 / dt_cap
                    alpha = settings.RTSP_CAPTURE_FPS_EMA_ALPHA
                    self._capture_fps = (
                        inst_fps
                        if self._capture_fps <= 0.0
                        else (1.0 - alpha) * self._capture_fps + alpha * inst_fps
                    )
            self._last_frame_mono = now_mono
            self._frame_id += 1
            fid = self._frame_id
            self._latest_packet = FramePacket(
                frame=frame,
                timestamp=now_mono,
                frame_id=fid,
                source_fps=source_fps if source_fps > 0.0 else settings.DEFAULT_VIDEO_FPS,
                frame_age_ms=0.0,
                is_stale=False,
            )
            self._unread = True
            self._is_opened = True
            self._last_error = None
            return fid

    def start(self, blocking: bool = False) -> bool:
        """Start the dedicated daemon FFmpeg stdout reader thread without blocking the caller.

        input: blocking (bool) unused for non-blocking subprocess pipe startup
        output: True when reader thread is active
        """
        _ = blocking
        with self._lock:
            if self._is_running:
                return True
            self._stop_event.clear()
            self._latest_packet = None
            self._unread = False
            self._frame_id = 0
            self._dropped_frames = 0
            self._stale_frames_dropped = 0
            self._capture_fps = 0.0
            self._last_frame_mono = None
            self._reconnect_attempts = 0
            self._is_opened = False
            self._last_error = None
            self._is_running = True

            worker = threading.Thread(
                target=self._reader_loop,
                name="DirectFFmpegPipeReader",
                daemon=True,
            )
            self._thread = worker
            self_ref = weakref.ref(self)

            def _cleanup_on_exit() -> None:
                """Terminate direct ffmpeg subprocess cleanly on interpreter exit.

                input: none
                output: None
                """
                inst = self_ref()
                if inst is not None and inst.is_running:
                    inst.stop()

            self._atexit_cb = _cleanup_on_exit
            atexit.register(_cleanup_on_exit)
            worker.start()
            return True

    def _reader_loop(self) -> None:
        """Continuously drain ffmpeg stdout with zero sleep and swap frames into the single slot.

        input: none
        output: None
        """
        transports = (
            (settings.RTSP_TRANSPORT_TCP, settings.RTSP_TRANSPORT_UDP)
            if self._rtsp_transport == settings.RTSP_TRANSPORT_TCP
            else (settings.RTSP_TRANSPORT_UDP, settings.RTSP_TRANSPORT_TCP)
        )
        transport_idx = 0

        while not self._stop_event.is_set():
            tr = transports[transport_idx % len(transports)]
            reader: Optional[ZeroLagStreamReader] = None
            frames_from_reader = 0
            try:
                reader = self._reader_factory(self._source, tr, self._width, self._height)
                with self._lock:
                    self._active_reader = reader
                    self._active_backend_label = reader.backend_label
                    self._is_opened = reader.is_opened
                if not reader.is_opened:
                    err_detail = getattr(reader, "_last_error", None) or f"Unable to start FFmpeg ({tr.upper()})"
                    with self._lock:
                        self._last_error = str(err_detail)
                        self._reconnect_attempts += 1
                    reader.release()
                    with self._lock:
                        self._active_reader = None
                    transport_idx += 1
                    self._stop_event.wait(timeout=self._reconnect_delay_sec)
                    continue

                # Drain ffmpeg stdout continuously with ZERO time.sleep() while stream is healthy
                while not self._stop_event.is_set() and reader.is_opened:
                    ok, bgr = reader.read_frame()
                    if ok and bgr is not None and bgr.size > 0:
                        frames_from_reader += 1
                        self.publish_frame(
                            frame=bgr,
                            capture_mono=time.perf_counter(),
                            source_fps=reader.source_fps,
                        )
                    else:
                        break
            except Exception as exc:
                with self._lock:
                    self._last_error = f"FFmpeg reader error: {exc}"
            finally:
                if reader is not None:
                    try:
                        reader.release()
                    except Exception:
                        pass
                with self._lock:
                    if self._active_reader is reader:
                        self._active_reader = None
                    self._is_opened = False

            if self._stop_event.is_set():
                break

            with self._lock:
                self._reconnect_attempts += 1
                if not self._last_error:
                    self._last_error = f"FFmpeg stream ({tr.upper()}) ended; reconnecting..."
            if frames_from_reader == 0:
                transport_idx += 1
            self._stop_event.wait(timeout=self._reconnect_delay_sec)

    def read_latest(self, copy: bool = True) -> Optional[FramePacket]:
        """Return the single latest decoded frame non-blockingly under a microsecond lock.

        input: copy (bool) whether to return an independent NumPy image copy
        output: latest FramePacket with live frame_age_ms and is_stale flag, or None
        """
        with self._lock:
            pkt = self._latest_packet
            if pkt is None:
                return None
            self._unread = False
            frame = pkt.frame.copy() if copy else pkt.frame
            ts = pkt.timestamp
            fid = pkt.frame_id
            src_fps = pkt.source_fps

        age_ms = max(0.0, (time.perf_counter() - ts) * settings.MS_PER_SECOND)
        return FramePacket(
            frame=frame,
            timestamp=ts,
            frame_id=fid,
            source_fps=src_fps,
            frame_age_ms=age_ms,
            is_stale=age_ms > self._max_frame_age_ms,
        )

    def read_fresh(
        self,
        copy: bool = True,
        max_age_ms: Optional[float] = None,
    ) -> Optional[FramePacket]:
        """Return the latest frame ONLY if within the freshness gate, rejecting stale frames.

        input: copy (bool), max_age_ms (Optional[float]) override freshness limit in ms
        output: fresh FramePacket or None when unavailable or stale
        """
        limit = self._max_frame_age_ms if max_age_ms is None else max(0.0, float(max_age_ms))
        pkt = self.read_latest(copy=copy)
        if pkt is None:
            return None
        if pkt.frame_age_ms > limit:
            with self._lock:
                self._stale_frames_dropped += 1
            return None
        return pkt

    def get_latest_frame(self, copy: bool = True) -> Optional[FramePacket]:
        """Alias returning the newest decoded frame packet non-blockingly.

        input: copy (bool)
        output: latest FramePacket or None
        """
        return self.read_latest(copy=copy)

    def stop(self) -> None:
        """Stop the reader thread and terminate ffmpeg.exe cleanly with zero zombie processes.

        input: none
        output: None
        """
        with self._lock:
            self._stop_event.set()
            reader = self._active_reader
            thread = self._thread
            atexit_cb = self._atexit_cb
            self._active_reader = None
            self._thread = None
            self._atexit_cb = None
            self._is_running = False
            self._is_opened = False

        if atexit_cb is not None:
            atexit.unregister(atexit_cb)

        if reader is not None:
            try:
                reader.release()
            except Exception:
                pass

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=settings.THREAD_JOIN_TIMEOUT_SEC)

    def __enter__(self) -> "DirectFFmpegStreamGrabber":
        """Start the direct FFmpeg grabber on context entry.

        input: none
        output: running DirectFFmpegStreamGrabber instance
        """
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Stop the direct FFmpeg grabber cleanly on context exit.

        input: exc_type (Any), exc_val (Any), exc_tb (Any)
        output: None
        """
        _ = (exc_type, exc_val, exc_tb)
        self.stop()
