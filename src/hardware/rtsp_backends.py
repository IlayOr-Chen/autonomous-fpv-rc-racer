"""Pluggable zero-buffer RTSP streaming backends (PyAV, FFmpeg pipe, and hardened OpenCV).

input: RTSP URL or camera source, requested backend ('auto'/'pyav'/'ffmpeg_pipe'/'opencv'), and transport ('udp'/'tcp'/'auto')
output: unified single-threaded low-delay stream reader with guaranteed clean subprocess/handle teardown
"""

from abc import ABC, abstractmethod
import importlib.util
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import settings
from src.hardware.frame_grabber import LatestFrameGrabber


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


def is_ffmpeg_cli_available() -> bool:
    """Check whether a standalone ffmpeg executable is reachable on the system PATH.

    input: none
    output: True when ffmpeg binary is available on PATH
    """
    return shutil.which("ffmpeg") is not None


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
    """Build a single-threaded zero-buffer FFmpeg subprocess command outputting raw YUV420p frames.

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
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-fflags",
        "nobuffer",
        "-flags",
        "low_delay",
        "-flags2",
        "fast",
        "-avioflags",
        "direct",
        "-probesize",
        "32",
        "-analyzeduration",
        "0",
        "-rtsp_transport",
        norm_transport,
        "-reorder_queue_size",
        "0",
        "-max_delay",
        "0",
        "-buffer_size",
        str(settings.RTSP_SOCKET_BUFFER_SIZE_BYTES),
        "-threads",
        str(settings.RTSP_PYAV_THREAD_COUNT),
        "-i",
        url,
        "-vf",
        f"scale={even_w}:{even_h}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        settings.RTSP_FFMPEG_PIPE_PIX_FMT,
        "-an",
        "-sn",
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

        import av  # Local import keeps PyAV optional when falling back to OpenCV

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
        self._yuv_buf: bytearray = bytearray(self._frame_bytes)
        self._yuv_mv: memoryview = memoryview(self._yuv_buf)
        self._yuv_view: np.ndarray = np.frombuffer(self._yuv_buf, dtype=np.uint8).reshape(
            (self._yuv_rows, self._width)
        )
        self._source_fps: float = settings.DEFAULT_VIDEO_FPS
        norm_tr = (
            settings.RTSP_TRANSPORT_TCP
            if transport.lower().strip() == settings.RTSP_TRANSPORT_TCP
            else settings.RTSP_TRANSPORT_UDP
        )
        self._backend_label: str = f"FFMPEG-{norm_tr.upper()}"
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._opened: bool = False

        if not is_ffmpeg_cli_available():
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
                bufsize=self._frame_bytes,
            )
            self._opened = self._proc.poll() is None and self._proc.stdout is not None
        except Exception:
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
    def _read_exact_into(stream: Any, target_mv: memoryview) -> bool:
        """Fill target_mv completely from a binary pipe using zero-allocation readinto calls.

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
        raw = stream.read(total)
        if not raw or len(raw) != total:
            return False
        target_mv[:] = raw
        return True

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read one exact YUV420p frame via pre-allocated readinto buffer and convert cleanly to BGR.

        input: none
        output: tuple of (success_bool, bgr_ndarray_or_None)
        """
        if not self.is_opened or self._proc is None or self._proc.stdout is None:
            return (False, None)
        try:
            if not self._read_exact_into(self._proc.stdout, self._yuv_mv):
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
