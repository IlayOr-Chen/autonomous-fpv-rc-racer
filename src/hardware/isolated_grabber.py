"""Process-isolated zero-copy SharedMemory video grabber eliminating main-process GIL & pipe lag.

input: RTSP URL or camera source, transport preference, and freshness gate threshold
output: zero-lag FramePacket stream decoded in a Windows spawn-safe child OS process via SharedMemory double-buffer
"""

import atexit
import multiprocessing
from multiprocessing import shared_memory
from multiprocessing.queues import Queue as MPQueue
import queue
import threading
import time
from typing import Any, Optional, Tuple, Union
import weakref

import numpy as np

from src.config import settings
from src.hardware.frame_grabber import CaptureFactory, FramePacket, LatestFrameGrabber
from src.hardware.rtsp_backends import (
    DirectFFmpegStreamGrabber,
    ZeroLagStreamReader,
    is_rtsp_source,
    open_zero_lag_stream,
    resolve_rtsp_backend,
)

# SharedMemory seqlock layout indices (int64 header + 2 int64 slot headers + 2 uint8 frame buffers)
_HDR_LATEST_SEQ: int = 0
_HDR_FRAMES_GRABBED: int = 1
_HDR_FRAMES_DROPPED: int = 2
_HDR_IS_OPENED: int = 3
_HDR_CAPTURE_FPS_MILLI: int = 4

_SLOT_BEGIN_SEQ: int = 0
_SLOT_END_SEQ: int = 1
_SLOT_HEIGHT: int = 2
_SLOT_WIDTH: int = 3
_SLOT_CHANNELS: int = 4
_SLOT_TS_NS: int = 5
_SLOT_FRAME_ID: int = 6
_SLOT_FPS_MILLI: int = 7

_SLOT_PAYLOAD_BYTES: int = (
    settings.SHM_MAX_FRAME_HEIGHT
    * settings.SHM_MAX_FRAME_WIDTH
    * settings.BGR_CHANNEL_COUNT
)
_HEADER_OFFSET_BYTES: int = settings.SHM_HEADER_FIELDS * settings.SHM_INT64_BYTES
_SLOTS_META_BYTES: int = (
    settings.SHM_SLOT_COUNT * settings.SHM_SLOT_FIELDS * settings.SHM_INT64_BYTES
)
_DATA_OFFSET_BYTES: int = _HEADER_OFFSET_BYTES + _SLOTS_META_BYTES
_TOTAL_SHM_BYTES: int = _DATA_OFFSET_BYTES + (settings.SHM_SLOT_COUNT * _SLOT_PAYLOAD_BYTES)
_NS_PER_SECOND: float = 1e9
_FPS_MILLI_SCALE: float = 1000.0


def _attach_shm_views(
    buf: Any,
) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]:
    """Create structured NumPy header, slot metadata, and payload views over a SharedMemory buffer.

    input: buf (memoryview / buffer from multiprocessing.shared_memory.SharedMemory)
    output: tuple of (header_i64, slots_meta_i64, tuple of flat uint8 slot payload views)
    """
    header = np.ndarray(
        (settings.SHM_HEADER_FIELDS,),
        dtype=np.int64,
        buffer=buf,
        offset=0,
    )
    slots_meta = np.ndarray(
        (settings.SHM_SLOT_COUNT, settings.SHM_SLOT_FIELDS),
        dtype=np.int64,
        buffer=buf,
        offset=_HEADER_OFFSET_BYTES,
    )
    payloads = tuple(
        np.ndarray(
            (_SLOT_PAYLOAD_BYTES,),
            dtype=np.uint8,
            buffer=buf,
            offset=_DATA_OFFSET_BYTES + idx * _SLOT_PAYLOAD_BYTES,
        )
        for idx in range(settings.SHM_SLOT_COUNT)
    )
    return (header, slots_meta, payloads)


def _isolated_stream_worker(
    source: Union[str, int],
    rtsp_backend: str,
    rtsp_transport: str,
    poll_sleep_sec: float,
    reconnect_delay_sec: float,
    stop_event: Any,
    shm_name: str,
    status_queue: Any,
) -> None:
    """Decode RTSP/camera video in an isolated OS process and publish zero-copy via SharedMemory seqlock.

    input: source (Union[str, int]), rtsp_backend (str), rtsp_transport (str), poll_sleep_sec (float), reconnect_delay_sec (float), stop_event (Event), shm_name (str), status_queue (Queue)
    output: None
    """
    shm: Optional[shared_memory.SharedMemory] = None
    reader: Optional[ZeroLagStreamReader] = None
    frame_id = 0
    seq = 0
    consecutive_fails = 0
    source_fps = settings.DEFAULT_VIDEO_FPS
    capture_fps = 0.0
    last_frame_mono: Optional[float] = None
    reconnect_count = 0
    is_live_rtsp = is_rtsp_source(source)
    _, default_tag = resolve_rtsp_backend(rtsp_backend, source)
    backend_label = f"{default_tag}-{rtsp_transport.upper()}" if is_live_rtsp else "CV-LOCAL"

    def _emit_status(is_opened: bool, err: Optional[str], reconnects: int, label: str) -> None:
        """Push latest connection status and active backend tag into the bounded status queue.

        input: is_opened (bool), err (Optional[str]), reconnects (int), label (str)
        output: None
        """
        while True:
            try:
                status_queue.get_nowait()
            except (queue.Empty, OSError, ValueError):
                break
        try:
            status_queue.put_nowait((is_opened, err, reconnects, label))
        except (queue.Full, OSError, ValueError):
            pass

    try:
        shm = shared_memory.SharedMemory(name=shm_name)
        header, slots_meta, payloads = _attach_shm_views(shm.buf)

        while not stop_event.is_set():
            if reader is None:
                try:
                    candidate = open_zero_lag_stream(
                        source=source,
                        backend=rtsp_backend,
                        transport=rtsp_transport,
                    )
                    if candidate is not None and candidate.is_opened:
                        reader = candidate
                        source_fps = reader.source_fps
                        backend_label = reader.backend_label
                        consecutive_fails = 0
                        last_frame_mono = None
                        header[_HDR_IS_OPENED] = 1
                        _emit_status(True, None, reconnect_count, backend_label)
                    else:
                        if candidate is not None:
                            candidate.release()
                        reconnect_count += 1
                        header[_HDR_IS_OPENED] = 0
                        _emit_status(
                            False,
                            f"Unable to open stream: {source}",
                            reconnect_count,
                            backend_label,
                        )
                        stop_event.wait(timeout=reconnect_delay_sec)
                        continue
                except Exception as exc:
                    reconnect_count += 1
                    header[_HDR_IS_OPENED] = 0
                    _emit_status(False, f"Capture open error: {exc}", reconnect_count, backend_label)
                    stop_event.wait(timeout=reconnect_delay_sec)
                    continue

            try:
                ret, frame = reader.read_frame()
            except Exception as exc:
                ret, frame = False, None
                _emit_status(False, f"Capture read error: {exc}", reconnect_count, backend_label)

            if not ret or frame is None or frame.size == 0:
                consecutive_fails += 1
                if consecutive_fails >= settings.FRAME_GRABBER_MAX_CONSECUTIVE_FAILS:
                    try:
                        reader.release()
                    except Exception:
                        pass
                    reader = None
                    reconnect_count += 1
                    header[_HDR_IS_OPENED] = 0
                    _emit_status(
                        False,
                        f"Stream interrupted ({source}); reconnecting...",
                        reconnect_count,
                        backend_label,
                    )
                    stop_event.wait(timeout=reconnect_delay_sec)
                elif not is_live_rtsp:
                    # Zero sleep on live RTSP streams; brief yield only for local file/webcam EOF poll
                    stop_event.wait(timeout=poll_sleep_sec)
                continue

            consecutive_fails = 0
            now_mono = time.perf_counter()
            if last_frame_mono is not None:
                dt_cap = now_mono - last_frame_mono
                if dt_cap > settings.EPSILON_SAFE_DIV:
                    inst_fps = 1.0 / dt_cap
                    alpha = settings.RTSP_CAPTURE_FPS_EMA_ALPHA
                    capture_fps = (
                        inst_fps
                        if capture_fps <= 0.0
                        else (1.0 - alpha) * capture_fps + alpha * inst_fps
                    )
            last_frame_mono = now_mono

            if not frame.flags["C_CONTIGUOUS"]:
                frame = np.ascontiguousarray(frame)
            h, w = frame.shape[:2]
            ch = frame.shape[2] if frame.ndim == settings.BGR_CHANNEL_COUNT else 1
            nbytes = int(frame.nbytes)
            if nbytes > _SLOT_PAYLOAD_BYTES:
                continue

            frame_id += 1
            seq += 1
            slot_idx = seq % settings.SHM_SLOT_COUNT
            now_ns = int(time.perf_counter_ns())

            # Lock-free seqlock write: begin_seq -> memcpy -> metadata -> end_seq -> latest_seq
            slots_meta[slot_idx, _SLOT_BEGIN_SEQ] = seq
            payloads[slot_idx][:nbytes] = frame.ravel()
            slots_meta[slot_idx, _SLOT_HEIGHT] = h
            slots_meta[slot_idx, _SLOT_WIDTH] = w
            slots_meta[slot_idx, _SLOT_CHANNELS] = ch
            slots_meta[slot_idx, _SLOT_TS_NS] = now_ns
            slots_meta[slot_idx, _SLOT_FRAME_ID] = frame_id
            slots_meta[slot_idx, _SLOT_FPS_MILLI] = int(round(source_fps * _FPS_MILLI_SCALE))
            slots_meta[slot_idx, _SLOT_END_SEQ] = seq
            header[_HDR_FRAMES_GRABBED] = frame_id
            header[_HDR_CAPTURE_FPS_MILLI] = int(round(capture_fps * _FPS_MILLI_SCALE))
            header[_HDR_IS_OPENED] = 1
            header[_HDR_LATEST_SEQ] = seq
    finally:
        if reader is not None:
            try:
                reader.release()
            except Exception:
                pass
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


class IsolatedStreamGrabber:
    """Zero-lag live video grabber decoding RTSP streams in an isolated OS process via SharedMemory.

    input: source (Union[str, int]), use_process (bool), capture_factory (Optional[CaptureFactory]), max_frame_age_ms (float), rtsp_transport (str)
    output: initialized IsolatedStreamGrabber exposing non-blocking fresh FramePacket reads
    """

    def __init__(
        self,
        source: Union[str, int] = settings.DEFAULT_RTSP_URL,
        use_process: bool = True,
        capture_factory: Optional[CaptureFactory] = None,
        poll_sleep_sec: float = settings.FRAME_GRABBER_POLL_SLEEP_SEC,
        reconnect_delay_sec: float = settings.FRAME_GRABBER_RECONNECT_DELAY_SEC,
        max_frame_age_ms: float = settings.MAX_FRESH_FRAME_AGE_MS,
        rtsp_transport: str = settings.RTSP_DEFAULT_TRANSPORT,
        rtsp_backend: str = settings.RTSP_DEFAULT_BACKEND,
    ) -> None:
        """Initialize SharedMemory process-isolated or in-process grabber backend and freshness gate.

        input: source (Union[str, int]), use_process (bool), capture_factory (Optional[CaptureFactory]), poll_sleep_sec (float), reconnect_delay_sec (float), max_frame_age_ms (float), rtsp_transport (str), rtsp_backend (str)
        output: None
        """
        self._source: Union[str, int] = source
        self._use_process: bool = bool(use_process) and (capture_factory is None)
        self._poll_sleep_sec: float = poll_sleep_sec
        self._reconnect_delay_sec: float = reconnect_delay_sec
        self._max_frame_age_ms: float = max(0.0, float(max_frame_age_ms))
        self._rtsp_transport: str = rtsp_transport.lower().strip()
        self._rtsp_backend: str = (rtsp_backend or settings.RTSP_DEFAULT_BACKEND).lower().strip()
        effective_backend, resolved_tag = resolve_rtsp_backend(self._rtsp_backend, source)
        self._active_backend_label: str = (
            f"{resolved_tag}-{self._rtsp_transport.upper()}"
            if is_rtsp_source(source)
            else "CV-LOCAL"
        )

        # Avoid double-IPC for ffmpeg_pipe: ffmpeg.exe is already its own OS process (zero Python GIL),
        # so delegate directly to DirectFFmpegStreamGrabber with single-slot overwrite (queue size = 0).
        use_direct_ffmpeg = (
            self._use_process
            and is_rtsp_source(source)
            and effective_backend == settings.RTSP_BACKEND_FFMPEG_PIPE
        )
        self._fallback: Optional[Union[LatestFrameGrabber, DirectFFmpegStreamGrabber]]
        if use_direct_ffmpeg:
            self._fallback = DirectFFmpegStreamGrabber(
                source=str(source),
                rtsp_transport=self._rtsp_transport,
                max_frame_age_ms=self._max_frame_age_ms,
                reconnect_delay_sec=reconnect_delay_sec,
            )
        elif not self._use_process:
            self._fallback = LatestFrameGrabber(
                source=source,
                capture_factory=capture_factory,
                poll_sleep_sec=poll_sleep_sec,
                reconnect_delay_sec=reconnect_delay_sec,
                rtsp_transport=self._rtsp_transport,
            )
        else:
            self._fallback = None

        self._lock: threading.Lock = threading.Lock()
        self._mp_ctx: Any = multiprocessing.get_context("spawn")
        self._proc: Optional[Any] = None
        self._stop_event: Optional[Any] = None
        self._status_queue: Optional[MPQueue[Any]] = None
        self._shm: Optional[shared_memory.SharedMemory] = None
        self._shm_header: Optional[np.ndarray] = None
        self._shm_slots: Optional[np.ndarray] = None
        self._shm_payloads: Optional[Tuple[np.ndarray, ...]] = None

        self._last_read_seq: int = 0
        self._latest_packet: Optional[FramePacket] = None
        self._dropped_frames: int = 0
        self._stale_frames_dropped: int = 0
        self._reconnect_attempts: int = 0
        self._is_running: bool = False
        self._is_opened: bool = False
        self._last_error: Optional[str] = None
        self._atexit_cb: Optional[Any] = None

    def _poll_status_queue(self) -> None:
        """Drain any pending worker connection-status updates without blocking.

        input: none
        output: None
        """
        status_q = self._status_queue
        if status_q is None:
            return
        while True:
            try:
                payload = status_q.get_nowait()
                self._is_opened = bool(payload[0])
                self._last_error = payload[1]
                self._reconnect_attempts = int(payload[2])
                if (
                    len(payload) >= settings.SHM_STATUS_TUPLE_LEN
                    and payload[settings.SHM_STATUS_BACKEND_INDEX]
                ):
                    self._active_backend_label = str(payload[settings.SHM_STATUS_BACKEND_INDEX])
            except (queue.Empty, OSError, ValueError):
                break

    @property
    def is_running(self) -> bool:
        """Return True while the stream decoder worker is active.

        input: none
        output: boolean active running flag
        """
        if self._fallback is not None:
            return self._fallback.is_running
        with self._lock:
            return self._is_running

    @property
    def is_opened(self) -> bool:
        """Return True once the underlying capture stream has opened successfully.

        input: none
        output: boolean stream open status
        """
        if self._fallback is not None:
            return self._fallback.is_opened
        with self._lock:
            self._poll_status_queue()
            if self._shm_header is not None:
                return bool(int(self._shm_header[_HDR_IS_OPENED]) > 0)
            return self._is_opened

    @property
    def last_error(self) -> Optional[str]:
        """Return the latest stream error string, or None when healthy.

        input: none
        output: Optional[str] human-readable error message
        """
        if self._fallback is not None:
            return self._fallback.last_error
        with self._lock:
            self._poll_status_queue()
            return self._last_error

    @property
    def frames_grabbed(self) -> int:
        """Return total frames decoded by the isolated worker process.

        input: none
        output: integer count of decoded frames
        """
        if self._fallback is not None:
            return self._fallback.frames_grabbed
        with self._lock:
            if self._shm_header is not None:
                return int(self._shm_header[_HDR_FRAMES_GRABBED])
            return 0

    @property
    def dropped_frames(self) -> int:
        """Return number of older unread frames skipped by the consumer.

        input: none
        output: integer count of skipped frames
        """
        if self._fallback is not None:
            return self._fallback.dropped_frames
        with self._lock:
            return self._dropped_frames

    @property
    def dropped_frames_count(self) -> int:
        """Return total count of overwritten or skipped frames in zero-backlog capture.

        input: none
        output: integer count of dropped frames
        """
        return self.dropped_frames

    @property
    def capture_fps(self) -> float:
        """Return live smoothed capture frame rate measured in the isolated decoder process.

        input: none
        output: measured capture FPS float (0.0 until frames arrive)
        """
        if self._fallback is not None:
            return self._fallback.capture_fps
        with self._lock:
            if self._shm_header is not None:
                return float(int(self._shm_header[_HDR_CAPTURE_FPS_MILLI])) / _FPS_MILLI_SCALE
            return 0.0

    @property
    def active_backend_label(self) -> str:
        """Return concise active RTSP backend and transport tag (e.g., PYAV-UDP or CV-UDP).

        input: none
        output: active backend label string
        """
        if self._fallback is not None:
            return self._fallback.active_backend_label
        with self._lock:
            self._poll_status_queue()
            return self._active_backend_label

    @property
    def stale_frames_dropped(self) -> int:
        """Return total frames rejected by the freshness age gate.

        input: none
        output: integer count of stale frames rejected
        """
        if self._fallback is not None:
            return self._fallback.stale_frames_dropped
        with self._lock:
            return self._stale_frames_dropped

    @property
    def frame_age_ms(self) -> float:
        """Return live age in milliseconds of the newest frame in shared memory.

        input: none
        output: elapsed milliseconds since capture (0.0 if no frame yet)
        """
        if self._fallback is not None:
            return self._fallback.frame_age_ms
        with self._lock:
            if self._shm_header is not None and self._shm_slots is not None:
                latest_seq = int(self._shm_header[_HDR_LATEST_SEQ])
                if latest_seq > 0:
                    slot_idx = latest_seq % settings.SHM_SLOT_COUNT
                    ts_ns = int(self._shm_slots[slot_idx, _SLOT_TS_NS])
                    if ts_ns > 0:
                        return max(
                            0.0,
                            (float(time.perf_counter_ns() - ts_ns) / _NS_PER_SECOND)
                            * settings.MS_PER_SECOND,
                        )
            if self._latest_packet is None:
                return 0.0
            ts = self._latest_packet.timestamp
        return max(0.0, (time.perf_counter() - ts) * settings.MS_PER_SECOND)

    def start(self, blocking: bool = False) -> bool:
        """Start the SharedMemory-backed isolated decoder OS process (or in-process fallback).

        input: blocking (bool) whether to wait briefly for initial open in fallback mode
        output: True when started cleanly
        """
        if self._fallback is not None:
            return self._fallback.start(blocking=blocking)

        with self._lock:
            if self._is_running:
                return True
            self._latest_packet = None
            self._last_read_seq = 0
            self._dropped_frames = 0
            self._stale_frames_dropped = 0
            self._reconnect_attempts = 0
            self._is_opened = False
            self._last_error = None

            shm = shared_memory.SharedMemory(create=True, size=_TOTAL_SHM_BYTES)
            header, slots_meta, payloads = _attach_shm_views(shm.buf)
            header[:] = 0
            slots_meta[:] = 0

            stop_ev = self._mp_ctx.Event()
            status_q = self._mp_ctx.Queue(maxsize=settings.ISOLATED_STREAM_QUEUE_MAXSIZE)
            proc = self._mp_ctx.Process(
                target=_isolated_stream_worker,
                args=(
                    self._source,
                    self._rtsp_backend,
                    self._rtsp_transport,
                    self._poll_sleep_sec,
                    self._reconnect_delay_sec,
                    stop_ev,
                    shm.name,
                    status_q,
                ),
                name="IsolatedStreamDecoder",
                daemon=True,
            )
            proc.start()

            self._shm = shm
            self._shm_header = header
            self._shm_slots = slots_meta
            self._shm_payloads = payloads
            self._stop_event = stop_ev
            self._status_queue = status_q
            self._proc = proc
            self._is_running = True

            self_ref = weakref.ref(self)

            def _cleanup_on_exit() -> None:
                """Ensure child decoder OS process and SharedMemory terminate cleanly on exit.

                input: none
                output: None
                """
                inst = self_ref()
                if inst is not None and inst.is_running:
                    inst.stop()

            self._atexit_cb = _cleanup_on_exit
            atexit.register(_cleanup_on_exit)
            return True

    def read_latest(self, copy: bool = True) -> Optional[FramePacket]:
        """Return the newest decoded frame directly from SharedMemory without blocking or pickling.

        input: copy (bool) whether to return an independent NumPy image copy
        output: latest FramePacket with live frame_age_ms and is_stale flag, or None
        """
        if self._fallback is not None:
            return self._fallback.read_latest(copy=copy)

        with self._lock:
            self._poll_status_queue()
            header = self._shm_header
            slots_meta = self._shm_slots
            payloads = self._shm_payloads
            if header is None or slots_meta is None or payloads is None:
                return None

            latest_seq = int(header[_HDR_LATEST_SEQ])
            if latest_seq <= 0:
                return None

            # If we already copied this exact sequence, return cached packet with refreshed age
            if latest_seq == self._last_read_seq and self._latest_packet is not None:
                cached = self._latest_packet
                age_ms = max(0.0, (time.perf_counter() - cached.timestamp) * settings.MS_PER_SECOND)
                return FramePacket(
                    frame=cached.frame.copy() if copy else cached.frame,
                    timestamp=cached.timestamp,
                    frame_id=cached.frame_id,
                    source_fps=cached.source_fps,
                    frame_age_ms=age_ms,
                    is_stale=age_ms > self._max_frame_age_ms,
                )

            # Lock-free seqlock read: retry up to SHM_MAX_READ_RETRIES if writer raced on same slot
            frame_copy: Optional[np.ndarray] = None
            ts_sec = 0.0
            fid = 0
            fps = settings.DEFAULT_VIDEO_FPS
            for _ in range(settings.SHM_MAX_READ_RETRIES):
                seq = int(header[_HDR_LATEST_SEQ])
                if seq <= 0:
                    return None
                slot_idx = seq % settings.SHM_SLOT_COUNT
                begin_seq = int(slots_meta[slot_idx, _SLOT_BEGIN_SEQ])
                if begin_seq != seq:
                    continue
                h = int(slots_meta[slot_idx, _SLOT_HEIGHT])
                w = int(slots_meta[slot_idx, _SLOT_WIDTH])
                ch = int(slots_meta[slot_idx, _SLOT_CHANNELS])
                ts_ns = int(slots_meta[slot_idx, _SLOT_TS_NS])
                fid = int(slots_meta[slot_idx, _SLOT_FRAME_ID])
                fps = float(slots_meta[slot_idx, _SLOT_FPS_MILLI]) / _FPS_MILLI_SCALE
                if h <= 0 or w <= 0 or ch <= 0:
                    continue
                nbytes = h * w * ch
                if nbytes > _SLOT_PAYLOAD_BYTES:
                    continue
                raw_copy = payloads[slot_idx][:nbytes].copy()
                end_seq = int(slots_meta[slot_idx, _SLOT_END_SEQ])
                if end_seq == begin_seq:
                    frame_copy = (
                        raw_copy.reshape((h, w, ch))
                        if ch > 1
                        else raw_copy.reshape((h, w))
                    )
                    ts_sec = float(ts_ns) / _NS_PER_SECOND
                    if self._last_read_seq > 0 and seq > (self._last_read_seq + 1):
                        self._dropped_frames += seq - self._last_read_seq - 1
                    self._last_read_seq = seq
                    self._is_opened = True
                    self._last_error = None
                    break

            if frame_copy is None:
                if self._latest_packet is None:
                    return None
                cached = self._latest_packet
                age_ms = max(0.0, (time.perf_counter() - cached.timestamp) * settings.MS_PER_SECOND)
                return FramePacket(
                    frame=cached.frame.copy() if copy else cached.frame,
                    timestamp=cached.timestamp,
                    frame_id=cached.frame_id,
                    source_fps=cached.source_fps,
                    frame_age_ms=age_ms,
                    is_stale=age_ms > self._max_frame_age_ms,
                )

            age_ms = max(0.0, (time.perf_counter() - ts_sec) * settings.MS_PER_SECOND)
            pkt = FramePacket(
                frame=frame_copy,
                timestamp=ts_sec,
                frame_id=fid,
                source_fps=fps if fps > 0.0 else settings.DEFAULT_VIDEO_FPS,
                frame_age_ms=age_ms,
                is_stale=age_ms > self._max_frame_age_ms,
            )
            self._latest_packet = pkt
            # frame_copy is already a freshly allocated NumPy array from SharedMemory; avoid double-copy
            return pkt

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
        if self._fallback is not None:
            return self._fallback.read_fresh(copy=copy, max_age_ms=limit)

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
        """Stop the isolated decoder OS process and release SharedMemory with zero orphans.

        input: none
        output: None
        """
        if self._fallback is not None:
            self._fallback.stop()
            return

        with self._lock:
            stop_ev = self._stop_event
            proc = self._proc
            status_q = self._status_queue
            shm = self._shm
            atexit_cb = self._atexit_cb
            self._stop_event = None
            self._proc = None
            self._status_queue = None
            self._shm = None
            self._shm_header = None
            self._shm_slots = None
            self._shm_payloads = None
            self._atexit_cb = None
            self._is_running = False
            self._is_opened = False

        if atexit_cb is not None:
            atexit.unregister(atexit_cb)

        if stop_ev is not None:
            stop_ev.set()

        if status_q is not None:
            while True:
                try:
                    status_q.get_nowait()
                except (queue.Empty, OSError, ValueError):
                    break

        if proc is not None and proc.is_alive():
            proc.join(timeout=settings.ISOLATED_STREAM_TERMINATE_TIMEOUT_SEC)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=settings.ISOLATED_STREAM_TERMINATE_TIMEOUT_SEC)

        if status_q is not None:
            try:
                status_q.close()
                status_q.cancel_join_thread()
            except Exception:
                pass

        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass

    def __enter__(self) -> "IsolatedStreamGrabber":
        """Start the isolated grabber on context entry.

        input: none
        output: running IsolatedStreamGrabber instance
        """
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Stop the isolated grabber safely on context exit.

        input: exc_type (Any), exc_val (Any), exc_tb (Any)
        output: None
        """
        _ = (exc_type, exc_val, exc_tb)
        self.stop()
