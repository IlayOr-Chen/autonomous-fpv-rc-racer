"""Process-isolated video stream grabber eliminating main-process GIL contention.

input: RTSP URL or camera source, transport preference, and freshness gate threshold
output: zero-lag FramePacket stream decoded in a Windows spawn-safe child OS process
"""

import atexit
import multiprocessing
from multiprocessing.queues import Queue as MPQueue
import queue
import threading
import time
from typing import Any, Optional, Tuple, Union
import weakref

import cv2
import numpy as np

from src.config import settings
from src.hardware.frame_grabber import CaptureFactory, FramePacket, LatestFrameGrabber


def _drain_and_put_latest(
    out_queue: Any,
    payload: Tuple[np.ndarray, float, int, float],
) -> int:
    """Replace any unread queue item with the newest decoded frame without blocking.

    input: out_queue (multiprocessing Queue), payload (tuple of frame, timestamp, frame_id, fps)
    output: number of older unread frames evicted from the queue
    """
    evicted = 0
    while True:
        try:
            out_queue.get_nowait()
            evicted += 1
        except queue.Empty:
            break
        except (OSError, ValueError):
            break
    try:
        out_queue.put_nowait(payload)
    except queue.Full:
        pass
    except (OSError, ValueError):
        pass
    return evicted


def _isolated_stream_worker(
    source: Union[str, int],
    rtsp_transport: str,
    poll_sleep_sec: float,
    reconnect_delay_sec: float,
    stop_event: Any,
    frame_queue: Any,
    status_queue: Any,
) -> None:
    """Decode RTSP/camera video inside an isolated child OS process off the main GIL.

    input: source (Union[str, int]), rtsp_transport (str), poll_sleep_sec (float), reconnect_delay_sec (float), stop_event (Event), frame_queue (Queue), status_queue (Queue)
    output: None
    """
    cap: Optional[cv2.VideoCapture] = None
    frame_id = 0
    consecutive_fails = 0
    source_fps = settings.DEFAULT_VIDEO_FPS

    def _emit_status(is_opened: bool, err: Optional[str], reconnects: int) -> None:
        """Push latest connection status into the bounded status queue.

        input: is_opened (bool), err (Optional[str]), reconnects (int)
        output: None
        """
        while True:
            try:
                status_queue.get_nowait()
            except queue.Empty:
                break
            except (OSError, ValueError):
                break
        try:
            status_queue.put_nowait((is_opened, err, reconnects))
        except (queue.Full, OSError, ValueError):
            pass

    reconnect_count = 0
    try:
        while not stop_event.is_set():
            if cap is None:
                try:
                    candidate = LatestFrameGrabber._default_capture_factory(
                        source,
                        transport=rtsp_transport,
                    )
                    if candidate is not None and candidate.isOpened():
                        cap = candidate
                        reported = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                        source_fps = reported if reported > 0.0 else settings.DEFAULT_VIDEO_FPS
                        consecutive_fails = 0
                        _emit_status(True, None, reconnect_count)
                    else:
                        if candidate is not None:
                            candidate.release()
                        reconnect_count += 1
                        _emit_status(False, f"Unable to open stream: {source}", reconnect_count)
                        stop_event.wait(timeout=reconnect_delay_sec)
                        continue
                except Exception as exc:
                    reconnect_count += 1
                    _emit_status(False, f"Capture open error: {exc}", reconnect_count)
                    stop_event.wait(timeout=reconnect_delay_sec)
                    continue

            try:
                grabbed = bool(cap.grab())
                if grabbed:
                    ret, frame = cap.retrieve()
                else:
                    ret, frame = False, None
            except Exception as exc:
                ret, frame = False, None
                _emit_status(False, f"Capture read error: {exc}", reconnect_count)

            if not ret or frame is None:
                consecutive_fails += 1
                if consecutive_fails >= settings.FRAME_GRABBER_MAX_CONSECUTIVE_FAILS:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    reconnect_count += 1
                    _emit_status(
                        False,
                        f"Stream interrupted ({source}); reconnecting...",
                        reconnect_count,
                    )
                    stop_event.wait(timeout=reconnect_delay_sec)
                else:
                    stop_event.wait(timeout=poll_sleep_sec)
                continue

            consecutive_fails = 0
            frame_id += 1
            now_mono = time.monotonic()
            _drain_and_put_latest(frame_queue, (frame, now_mono, frame_id, source_fps))
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


class IsolatedStreamGrabber:
    """Zero-lag live video grabber decoding RTSP streams in a separate OS process.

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
    ) -> None:
        """Initialize process-isolated or in-process grabber backend and freshness gate.

        input: source (Union[str, int]), use_process (bool), capture_factory (Optional[CaptureFactory]), poll_sleep_sec (float), reconnect_delay_sec (float), max_frame_age_ms (float), rtsp_transport (str)
        output: None
        """
        self._source: Union[str, int] = source
        self._use_process: bool = bool(use_process) and (capture_factory is None)
        self._poll_sleep_sec: float = poll_sleep_sec
        self._reconnect_delay_sec: float = reconnect_delay_sec
        self._max_frame_age_ms: float = max(0.0, float(max_frame_age_ms))
        self._rtsp_transport: str = rtsp_transport.lower().strip()

        self._fallback: Optional[LatestFrameGrabber] = (
            None
            if self._use_process
            else LatestFrameGrabber(
                source=source,
                capture_factory=capture_factory,
                poll_sleep_sec=poll_sleep_sec,
                reconnect_delay_sec=reconnect_delay_sec,
                rtsp_transport=self._rtsp_transport,
            )
        )

        self._lock: threading.Lock = threading.Lock()
        self._mp_ctx: Any = multiprocessing.get_context("spawn")
        self._proc: Optional[Any] = None
        self._stop_event: Optional[Any] = None
        self._frame_queue: Optional[MPQueue[Any]] = None
        self._status_queue: Optional[MPQueue[Any]] = None
        self._receiver_thread: Optional[threading.Thread] = None
        self._receiver_stop: threading.Event = threading.Event()

        self._latest_packet: Optional[FramePacket] = None
        self._unread_flag: bool = False
        self._frames_grabbed: int = 0
        self._dropped_frames: int = 0
        self._stale_frames_dropped: int = 0
        self._reconnect_attempts: int = 0
        self._is_running: bool = False
        self._is_opened: bool = False
        self._last_error: Optional[str] = None
        self._atexit_cb: Optional[Any] = None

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
            return self._last_error

    @property
    def frames_grabbed(self) -> int:
        """Return total frames received from the decoder worker.

        input: none
        output: integer count of received frames
        """
        if self._fallback is not None:
            return self._fallback.frames_grabbed
        with self._lock:
            return self._frames_grabbed

    @property
    def dropped_frames(self) -> int:
        """Return number of older unread frames overwritten by fresher frames.

        input: none
        output: integer count of dropped frames
        """
        if self._fallback is not None:
            return self._fallback.dropped_frames
        with self._lock:
            return self._dropped_frames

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
        """Return live age in milliseconds of the newest cached frame.

        input: none
        output: elapsed milliseconds since capture (0.0 if no frame yet)
        """
        if self._fallback is not None:
            return self._fallback.frame_age_ms
        with self._lock:
            if self._latest_packet is None:
                return 0.0
            ts = self._latest_packet.timestamp
        return max(0.0, (time.monotonic() - ts) * settings.MS_PER_SECOND)

    def start(self, blocking: bool = False) -> bool:
        """Start the isolated decoder OS process (or in-process fallback).

        input: blocking (bool) whether to wait briefly for initial open in fallback mode
        output: True when started cleanly
        """
        if self._fallback is not None:
            return self._fallback.start(blocking=blocking)

        with self._lock:
            if self._is_running:
                return True
            self._latest_packet = None
            self._unread_flag = False
            self._frames_grabbed = 0
            self._dropped_frames = 0
            self._stale_frames_dropped = 0
            self._reconnect_attempts = 0
            self._is_opened = False
            self._last_error = None
            self._receiver_stop.clear()

            stop_ev = self._mp_ctx.Event()
            frame_q = self._mp_ctx.Queue(maxsize=settings.ISOLATED_STREAM_QUEUE_MAXSIZE)
            status_q = self._mp_ctx.Queue(maxsize=settings.ISOLATED_STREAM_QUEUE_MAXSIZE)
            proc = self._mp_ctx.Process(
                target=_isolated_stream_worker,
                args=(
                    self._source,
                    self._rtsp_transport,
                    self._poll_sleep_sec,
                    self._reconnect_delay_sec,
                    stop_ev,
                    frame_q,
                    status_q,
                ),
                name="IsolatedStreamDecoder",
                daemon=True,
            )
            proc.start()

            self._stop_event = stop_ev
            self._frame_queue = frame_q
            self._status_queue = status_q
            self._proc = proc
            self._is_running = True

            self._receiver_thread = threading.Thread(
                target=self._receiver_loop,
                name="IsolatedStreamReceiver",
                daemon=True,
            )
            self._receiver_thread.start()

            self_ref = weakref.ref(self)

            def _cleanup_on_exit() -> None:
                """Ensure child decoder OS process terminates cleanly on interpreter exit.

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
        """Return the newest decoded frame packet without blocking on capture I/O.

        input: copy (bool) whether to return an independent NumPy image copy
        output: latest FramePacket with live frame_age_ms and is_stale flag, or None
        """
        if self._fallback is not None:
            return self._fallback.read_latest(copy=copy)

        with self._lock:
            if self._latest_packet is None:
                return None
            pkt = self._latest_packet
            self._unread_flag = False

        age_ms = max(0.0, (time.monotonic() - pkt.timestamp) * settings.MS_PER_SECOND)
        return FramePacket(
            frame=pkt.frame.copy() if copy else pkt.frame,
            timestamp=pkt.timestamp,
            frame_id=pkt.frame_id,
            source_fps=pkt.source_fps,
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
        """Stop the isolated decoder OS process cleanly with zero orphan processes.

        input: none
        output: None
        """
        if self._fallback is not None:
            self._fallback.stop()
            return

        self._receiver_stop.set()
        with self._lock:
            stop_ev = self._stop_event
            proc = self._proc
            frame_q = self._frame_queue
            status_q = self._status_queue
            recv_t = self._receiver_thread
            atexit_cb = self._atexit_cb
            self._stop_event = None
            self._proc = None
            self._frame_queue = None
            self._status_queue = None
            self._receiver_thread = None
            self._atexit_cb = None
            self._is_running = False
            self._is_opened = False

        if atexit_cb is not None:
            atexit.unregister(atexit_cb)

        if stop_ev is not None:
            stop_ev.set()

        # Drain queues so child process never blocks flushing IPC pipes during exit
        for q_obj in (frame_q, status_q):
            if q_obj is not None:
                while True:
                    try:
                        q_obj.get_nowait()
                    except (queue.Empty, OSError, ValueError):
                        break

        if recv_t is not None and recv_t.is_alive():
            recv_t.join(timeout=settings.THREAD_JOIN_TIMEOUT_SEC)

        if proc is not None and proc.is_alive():
            proc.join(timeout=settings.ISOLATED_STREAM_TERMINATE_TIMEOUT_SEC)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=settings.ISOLATED_STREAM_TERMINATE_TIMEOUT_SEC)

        for q_obj in (frame_q, status_q):
            if q_obj is not None:
                try:
                    q_obj.close()
                    q_obj.cancel_join_thread()
                except Exception:
                    pass

    def _receiver_loop(self) -> None:
        """Continuously drain IPC queues into the micro-locked latest-frame slot.

        input: none
        output: None
        """
        while not self._receiver_stop.is_set():
            with self._lock:
                frame_q = self._frame_queue
                status_q = self._status_queue
            if frame_q is None:
                break

            if status_q is not None:
                try:
                    is_opened, err_msg, reconnects = status_q.get_nowait()
                    with self._lock:
                        self._is_opened = bool(is_opened)
                        self._last_error = err_msg
                        self._reconnect_attempts = int(reconnects)
                except (queue.Empty, OSError, ValueError):
                    pass

            try:
                frame, ts_mono, fid, fps = frame_q.get(
                    timeout=settings.ISOLATED_STREAM_POLL_TIMEOUT_SEC
                )
            except queue.Empty:
                continue
            except (OSError, ValueError, EOFError):
                break

            with self._lock:
                if self._unread_flag:
                    self._dropped_frames += 1
                self._frames_grabbed += 1
                self._latest_packet = FramePacket(
                    frame=frame,
                    timestamp=float(ts_mono),
                    frame_id=int(fid),
                    source_fps=float(fps),
                    frame_age_ms=0.0,
                    is_stale=False,
                )
                self._unread_flag = True
                self._is_opened = True
                self._last_error = None
