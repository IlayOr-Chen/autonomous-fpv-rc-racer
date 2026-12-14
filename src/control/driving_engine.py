"""Decoupled background real-time driving engine running off the PyQt6 GUI thread.

input: frame grabber, vision pipeline, autopilot controller, car driver, renderer, and optional recorder
output: high-rate Vision -> Control -> UDP -> Recording execution publishing immutable EngineDisplaySnapshot objects
"""

from dataclasses import dataclass
import threading
import time
from typing import Any, Optional

import numpy as np

from src.config import TunableProfile, settings
from src.control.autopilot import AutopilotController
from src.control.models import ControlCommand, ManualInputState
from src.hardware.car_interface import CarInterface
from src.recorder.race_recorder import RaceRecorder
from src.vision.models import VisionResult
from src.vision.pipeline import ColorAgnosticVisionPipeline
from src.vision.renderer import TeslaOverlayRenderer


@dataclass(frozen=True)
class EngineDisplaySnapshot:
    """Immutable snapshot published by ``AutonomousEngineLoop`` for lightweight GUI painting.

    input: raw_frame (np.ndarray), overlay_frame (np.ndarray), vision (Optional[VisionResult]), command (ControlCommand), fps (float), frame_age_ms (float), frame_id (int), source_fps (float), timestamp_mono (float), stale_dropped (int)
    output: immutable EngineDisplaySnapshot dataclass
    """

    raw_frame: np.ndarray
    overlay_frame: np.ndarray
    vision: Optional[VisionResult]
    command: ControlCommand
    fps: float
    frame_age_ms: float
    frame_id: int
    source_fps: float
    timestamp_mono: float
    stale_dropped: int = 0


class AutonomousEngineLoop:
    """Dedicated worker thread executing Grab -> Vision -> Control -> UDP off the GUI thread.

    input: grabber (Any), vision (ColorAgnosticVisionPipeline), autopilot (AutopilotController), car (Optional[CarInterface]), renderer (Optional[TeslaOverlayRenderer]), recorder (Optional[RaceRecorder])
    output: initialized AutonomousEngineLoop ready to start or step deterministically
    """

    def __init__(
        self,
        grabber: Any,
        vision: ColorAgnosticVisionPipeline,
        autopilot: AutopilotController,
        car: Optional[CarInterface] = None,
        renderer: Optional[TeslaOverlayRenderer] = None,
        recorder: Optional[RaceRecorder] = None,
        is_live_rc: bool = True,
        loop_interval_sec: float = settings.DRIVING_ENGINE_LOOP_INTERVAL_SEC,
    ) -> None:
        """Initialize worker synchronization primitives and shared state pointers.

        input: grabber (Any), vision (ColorAgnosticVisionPipeline), autopilot (AutopilotController), car (Optional[CarInterface]), renderer (Optional[TeslaOverlayRenderer]), recorder (Optional[RaceRecorder]), is_live_rc (bool), loop_interval_sec (float)
        output: None
        """
        self._grabber: Any = grabber
        self._vision: ColorAgnosticVisionPipeline = vision
        self._autopilot: AutopilotController = autopilot
        self._car: Optional[CarInterface] = car
        self._renderer: TeslaOverlayRenderer = (
            renderer if renderer is not None else TeslaOverlayRenderer()
        )
        self._recorder: Optional[RaceRecorder] = recorder
        self._is_live_rc: bool = bool(is_live_rc)
        self._loop_interval_sec: float = max(
            settings.DRIVING_ENGINE_IDLE_SLEEP_SEC,
            float(loop_interval_sec),
        )

        # Tiny state lock held ONLY for microseconds (pointer swap / scalar flags)
        self._state_lock: threading.Lock = threading.Lock()
        # Separate compute lock protecting vision/autopilot objects during live profile swaps
        self._compute_lock: threading.Lock = threading.Lock()
        self._stop_event: threading.Event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running: bool = False

        self._latest_snapshot: Optional[EngineDisplaySnapshot] = None
        self._manual_input: ManualInputState = ManualInputState()
        self._show_horizon: bool = True
        self._show_debug_mask: bool = True
        self._last_frame_id: int = 0
        self._last_step_mono: float = time.monotonic()
        self._last_overlay_mono: float = 0.0
        self._smoothed_fps: float = settings.DEFAULT_VIDEO_FPS
        self._cycles_executed: int = 0

    @property
    def is_running(self) -> bool:
        """Return True while the background real-time driving thread is active.

        input: none
        output: boolean active running flag
        """
        with self._state_lock:
            return self._running

    @property
    def cycles_executed(self) -> int:
        """Return total processed frame cycles executed by the engine worker.

        input: none
        output: integer count of completed control cycles
        """
        with self._state_lock:
            return self._cycles_executed

    def start(self) -> None:
        """Launch the dedicated background real-time driving worker thread.

        input: none
        output: None
        """
        with self._state_lock:
            if self._running:
                return
            self._stop_event.clear()
            self._running = True
            self._last_step_mono = time.monotonic()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="AutonomousDrivingEngine",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop the background real-time driving thread cleanly without blocking indefinitely.

        input: none
        output: None
        """
        self._stop_event.set()
        with self._state_lock:
            thread = self._thread
            self._thread = None
            self._running = False
        if thread is not None and thread.is_alive():
            thread.join(timeout=settings.THREAD_JOIN_TIMEOUT_SEC)

    def get_latest_snapshot(self) -> Optional[EngineDisplaySnapshot]:
        """Return the newest display/telemetry snapshot in microseconds without blocking.

        input: none
        output: latest immutable EngineDisplaySnapshot or None if no frame processed yet
        """
        with self._state_lock:
            return self._latest_snapshot

    def set_manual_input(self, manual_input: ManualInputState) -> None:
        """Copy latest manual keyboard state atomically for worker-thread reads.

        input: manual_input (ManualInputState)
        output: None
        """
        copied = ManualInputState(
            forward=manual_input.forward,
            backward=manual_input.backward,
            left=manual_input.left,
            right=manual_input.right,
            speed_override_pct=manual_input.speed_override_pct,
        )
        with self._state_lock:
            self._manual_input = copied

    def set_overlay_flags(self, show_horizon: bool, show_debug_mask: bool) -> None:
        """Update HUD overlay visibility flags without locking vision execution.

        input: show_horizon (bool), show_debug_mask (bool)
        output: None
        """
        with self._state_lock:
            self._show_horizon = bool(show_horizon)
            self._show_debug_mask = bool(show_debug_mask)

    def update_profile(self, profile: TunableProfile) -> None:
        """Thread-safely propagate updated tuning parameters into vision and autopilot.

        input: profile (TunableProfile)
        output: None
        """
        with self._compute_lock:
            self._vision.update_profile(profile)
            self._autopilot.update_profile(profile)

    def step_once(self) -> Optional[EngineDisplaySnapshot]:
        """Run one non-blocking Grab -> Vision -> Control -> UDP -> Record cycle.

        input: none
        output: newly published EngineDisplaySnapshot if a fresh frame was processed, else None
        """
        if hasattr(self._grabber, "read_fresh"):
            pkt = self._grabber.read_fresh(copy=True)
        else:
            pkt = self._grabber.read_latest(copy=True)

        if pkt is None or pkt.frame_id == self._last_frame_id:
            return None

        now = time.monotonic()
        dt = max(
            settings.GUI_TICK_MIN_DT_SEC,
            min(settings.GUI_TICK_MAX_DT_SEC, now - self._last_step_mono),
        )
        self._last_step_mono = now
        self._last_frame_id = pkt.frame_id

        inst_fps = 1.0 / dt
        alpha = settings.GUI_FPS_SMOOTH_ALPHA
        self._smoothed_fps = (1.0 - alpha) * self._smoothed_fps + alpha * inst_fps

        with self._state_lock:
            manual_keys = self._manual_input
            show_horizon = self._show_horizon
            show_debug = self._show_debug_mask

        is_recording = bool(self._recorder is not None and self._recorder.is_recording)
        overlay_due = is_recording or (
            self._last_overlay_mono <= 0.0
            or (now - self._last_overlay_mono)
            >= (float(settings.GUI_DISPLAY_INTERVAL_MS) / settings.MS_PER_SECOND)
        )

        with self._compute_lock:
            is_manual = self._autopilot.mode == settings.MODE_MANUAL
            if is_manual:
                cmd = self._autopilot.compute_command(
                    vision=None,
                    dt=dt,
                    manual_input=manual_keys,
                )
                if self._car is not None and self._car.is_connected:
                    self._autopilot.apply_to_car(self._car, cmd)
                if not overlay_due:
                    with self._state_lock:
                        self._cycles_executed += 1
                    return None

            want_debug = show_debug and overlay_due
            vision = self._vision.process(
                pkt.frame,
                dt=dt,
                build_debug_mask=want_debug,
            )
            if not is_manual:
                if self._is_live_rc:
                    self._autopilot.configure_source_latency(
                        is_live_rc=True,
                        measured_frame_age_ms=pkt.frame_age_ms + vision.processing_ms,
                    )
                cmd = self._autopilot.compute_command(
                    vision=vision,
                    dt=dt,
                    manual_input=manual_keys,
                )
                if self._car is not None and self._car.is_connected:
                    self._autopilot.apply_to_car(self._car, cmd)

        if overlay_due:
            self._last_overlay_mono = now
            overlay = self._renderer.render(
                frame_bgr=pkt.frame,
                vision=vision,
                wheel_pct=cmd.wheel_pct,
                speed_pct=cmd.speed_pct,
                fps=self._smoothed_fps,
                mode=cmd.mode,
                show_horizon=show_horizon,
                show_debug_mask=show_debug,
                drive_state=cmd.drive_state,
                corner_phase=cmd.corner_phase,
                speed_state=cmd.speed_state,
                upcoming_turn_label=cmd.upcoming_turn_label,
                turn_memory_active=cmd.turn_memory_active,
                control_tier=cmd.control_tier,
                frame_age_ms=pkt.frame_age_ms,
                nav_intent=cmd.nav_intent,
                nav_committed=cmd.nav_committed,
                nav_confidence=cmd.nav_confidence,
            )
        else:
            overlay = pkt.frame

        if is_recording and self._recorder is not None:
            self._recorder.write_frame(
                raw_frame_bgr=pkt.frame,
                overlay_frame_bgr=overlay,
                wheel_pct=cmd.wheel_pct,
                speed_pct=cmd.speed_pct,
                elapsed_time_sec=None,
                e_near=vision.e_near,
                e_far=vision.e_far,
                bend_metric=vision.bend_metric,
                confidence=vision.confidence,
                drive_state=cmd.speed_state,
            )

        stale_dropped = int(getattr(self._grabber, "stale_frames_dropped", 0))
        snapshot = EngineDisplaySnapshot(
            raw_frame=pkt.frame,
            overlay_frame=overlay,
            vision=vision,
            command=cmd,
            fps=self._smoothed_fps,
            frame_age_ms=pkt.frame_age_ms,
            frame_id=pkt.frame_id,
            source_fps=pkt.source_fps,
            timestamp_mono=now,
            stale_dropped=stale_dropped,
        )
        with self._state_lock:
            self._latest_snapshot = snapshot
            self._cycles_executed += 1
        return snapshot

    def _run_loop(self) -> None:
        """Background real-time worker loop executing control ticks off the GUI thread.

        input: none
        output: None
        """
        while not self._stop_event.is_set():
            cycle_t0 = time.monotonic()
            snap = self.step_once()
            if snap is None:
                self._stop_event.wait(timeout=settings.DRIVING_ENGINE_IDLE_SLEEP_SEC)
            else:
                elapsed = time.monotonic() - cycle_t0
                rem = self._loop_interval_sec - elapsed
                if rem > 0.0:
                    self._stop_event.wait(timeout=rem)
