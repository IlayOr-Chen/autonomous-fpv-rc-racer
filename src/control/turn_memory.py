"""Predictive Turn Memory Planner buffering upcoming bends before dashes exit FOV.

Monitors ground-plane upcoming dash curvature across consecutive frames, queues
confirmed LEFT/RIGHT turns with sharpness and estimated time-to-entry, and
executes strong cornering lock whenever near dashes temporarily exit the wide-angle
camera mid-turn without snapping to 50% or locking onto solid outer borders.
"""

from dataclasses import dataclass
import math
from typing import Optional

from src.config import settings


@dataclass(frozen=True)
class BufferedTurn:
    """Queued upcoming turn observation stored by ``TurnMemoryPlanner``.

    input: direction (int -1 left / +1 right), sharpness (float in [0, 1]), estimated_time_to_entry (float sec), confidence (float in [0, 1])
    output: immutable BufferedTurn dataclass
    """

    direction: int
    sharpness: float
    estimated_time_to_entry: float
    confidence: float

    @property
    def direction_label(self) -> str:
        """Return human-readable turn direction label ('RIGHT' or 'LEFT').

        input: none
        output: uppercase direction string
        """
        return "RIGHT" if self.direction > 0 else "LEFT"


@dataclass(frozen=True)
class TurnMemoryDecision:
    """Per-frame output emitted by ``TurnMemoryPlanner.update()``.

    input: executing (bool), wheel_override_pct (Optional[float]), speed_cap_factor (float), upcoming_turn (Optional[BufferedTurn]), active_direction (int)
    output: immutable TurnMemoryDecision dataclass
    """

    executing: bool
    wheel_override_pct: Optional[float]
    speed_cap_factor: float
    upcoming_turn: Optional[BufferedTurn]
    active_direction: int


class TurnMemoryPlanner:
    """Buffers upcoming bends seen in upper ROI and executes them cleanly when dashes exit FOV.

    input: none
    output: initialized TurnMemoryPlanner with empty turn buffer
    """

    def __init__(self) -> None:
        """Initialize turn observation streaks, buffered turn slot, and execution timers.

        input: none
        output: None
        """
        self._candidate_dir: int = 0
        self._candidate_streak: int = 0
        self._buffered_turn: Optional[BufferedTurn] = None
        self._buffer_age_sec: float = 0.0
        self._executing: bool = False
        self._exec_elapsed_sec: float = 0.0
        self._exit_aligned_streak: int = 0
        self._opposite_flip_streak: int = 0

    @property
    def upcoming_turn(self) -> Optional[BufferedTurn]:
        """Return currently buffered upcoming turn if any.

        input: none
        output: Optional[BufferedTurn] queued for execution or None
        """
        return self._buffered_turn

    @property
    def is_executing(self) -> bool:
        """Return True while actively executing a remembered turn on sparse/lost dashes.

        input: none
        output: bool active execution status
        """
        return self._executing

    def reset(self) -> None:
        """Clear all buffered turn memory, candidate streaks, and execution timers.

        input: none
        output: None
        """
        self._candidate_dir = 0
        self._candidate_streak = 0
        self._buffered_turn = None
        self._buffer_age_sec = 0.0
        self._executing = False
        self._exec_elapsed_sec = 0.0
        self._exit_aligned_streak = 0
        self._opposite_flip_streak = 0

    def update(
        self,
        detected: bool,
        num_dashes: int,
        near_slope: float,
        far_slope: float,
        bend_metric: float,
        lateral_error: float,
        confidence: float,
        speed_mps: float,
        dt: float,
        chain_tip_x_norm: float = 0.0,
        far_lateral_error: float = 0.0,
    ) -> TurnMemoryDecision:
        """Queue upcoming turns, fast-flip on S-bends, and hold full lock until exit dashes align.

        input: detected (bool), num_dashes (int), near_slope (float), far_slope (float), bend_metric (float), lateral_error (float), confidence (float), speed_mps (float), dt (float), chain_tip_x_norm (float), far_lateral_error (float)
        output: TurnMemoryDecision specifying queued turn and full-lock execution override
        """
        safe_dt = max(
            settings.PID_MIN_DT_SEC,
            min(settings.PID_MAX_DT_SEC, float(dt) if math.isfinite(dt) else settings.SIM_DT_SEC),
        )
        psi_near = float(near_slope) if math.isfinite(near_slope) else 0.0
        psi_far = float(far_slope) if math.isfinite(far_slope) else 0.0
        bend = max(0.0, min(1.0, float(bend_metric) if math.isfinite(bend_metric) else 0.0))
        lat = float(lateral_error) if math.isfinite(lateral_error) else 0.0
        far_lat = float(far_lateral_error) if math.isfinite(far_lateral_error) else 0.0
        tip_x = float(chain_tip_x_norm) if math.isfinite(chain_tip_x_norm) else 0.0
        conf = max(0.0, min(1.0, float(confidence) if math.isfinite(confidence) else 0.0))
        v_mps = max(settings.STANLEY_SOFTENING_MPS, float(speed_mps) if math.isfinite(speed_mps) else 0.0)
        trusted_frame = bool(detected and conf >= settings.TURN_CONFIRM_MIN_CONFIDENCE)

        # 0. Fast S-Turn Reversal: 2 consecutive trusted frames inside corridor (< 1.0 lane widths)
        #    showing upcoming curve in opposite direction immediately cancel stale lock and flip cleanly
        if self._buffered_turn is not None and trusted_frame:
            opp_dir = -self._buffered_turn.direction
            in_corridor = abs(far_lat) < settings.S_CURVE_REVERSAL_ARM_CORRIDOR
            opp_far_curve = in_corridor and (
                (psi_far * float(opp_dir)) >= settings.S_TURN_FLIP_MIN_FAR_SLOPE_RAD
                or (far_lat * float(opp_dir)) >= settings.S_TURN_FLIP_MIN_FAR_ERR
            )
            if opp_far_curve:
                self._opposite_flip_streak += 1
                if self._opposite_flip_streak >= settings.S_TURN_FLIP_CONFIRM_FRAMES:
                    new_sharpness = max(
                        0.0,
                        min(
                            1.0,
                            max(
                                bend,
                                abs(psi_far)
                                / max(settings.EPSILON_SAFE_DIV, settings.BEND_SLOPE_NORMALIZER_RAD),
                                abs(far_lat),
                            ),
                        ),
                    )
                    est_tte = settings.HOMOGRAPHY_DST_FAR_Z_M / max(
                        settings.EPSILON_SAFE_DIV,
                        v_mps * 2.0,
                    )
                    self._buffered_turn = BufferedTurn(
                        direction=opp_dir,
                        sharpness=new_sharpness,
                        estimated_time_to_entry=est_tte,
                        confidence=conf,
                    )
                    self._executing = False
                    self._exec_elapsed_sec = 0.0
                    self._buffer_age_sec = 0.0
                    self._exit_aligned_streak = 0
                    self._opposite_flip_streak = 0
                    self._candidate_dir = opp_dir
                    self._candidate_streak = settings.TURN_MEMORY_CONFIRM_FRAMES
                    return TurnMemoryDecision(
                        executing=False,
                        wheel_override_pct=None,
                        speed_cap_factor=1.0,
                        upcoming_turn=self._buffered_turn,
                        active_direction=opp_dir,
                    )
            else:
                self._opposite_flip_streak = 0
        elif self._buffered_turn is None:
            self._opposite_flip_streak = 0

        # 1. Queue upcoming sharp turns ONLY on trusted frames (detected & confidence >= 0.5)
        if trusted_frame and num_dashes >= settings.TURN_MEMORY_EXIT_MIN_DASHES:
            slope_signal = psi_far if abs(psi_far) >= abs(psi_far - psi_near) else (psi_far - psi_near)
            edge_terminates_right = (
                tip_x >= settings.TURN_QUEUE_EDGE_X_NORM
                and (psi_far > settings.STRAIGHT_SLOPE_DEADBAND_RAD or psi_near > settings.STRAIGHT_SLOPE_DEADBAND_RAD)
            )
            edge_terminates_left = (
                tip_x <= -settings.TURN_QUEUE_EDGE_X_NORM
                and (psi_far < -settings.STRAIGHT_SLOPE_DEADBAND_RAD or psi_near < -settings.STRAIGHT_SLOPE_DEADBAND_RAD)
            )
            strong_bend = (
                abs(psi_far) >= settings.SHARP_TURN_DETECT_SLOPE_RAD
                or abs(psi_far - psi_near) >= settings.TURN_MEMORY_UPCOMING_SLOPE_RAD
                or bend >= settings.TURN_MEMORY_MIN_BEND_METRIC
                or edge_terminates_right
                or edge_terminates_left
            )
            if strong_bend:
                if edge_terminates_right:
                    obs_dir = 1
                elif edge_terminates_left:
                    obs_dir = -1
                elif abs(slope_signal) > settings.STRAIGHT_SLOPE_DEADBAND_RAD:
                    obs_dir = 1 if slope_signal > 0.0 else -1
                else:
                    obs_dir = 0

                if obs_dir != 0:
                    if obs_dir == self._candidate_dir:
                        self._candidate_streak += 1
                    else:
                        self._candidate_dir = obs_dir
                        self._candidate_streak = 1

                    if self._candidate_streak >= settings.TURN_MEMORY_CONFIRM_FRAMES:
                        sharpness = max(
                            0.0,
                            min(
                                1.0,
                                max(
                                    bend,
                                    abs(slope_signal) / max(settings.EPSILON_SAFE_DIV, settings.BEND_SLOPE_NORMALIZER_RAD),
                                    abs(tip_x),
                                ),
                            ),
                        )
                        est_tte = settings.HOMOGRAPHY_DST_FAR_Z_M / max(settings.EPSILON_SAFE_DIV, v_mps * 2.0)
                        self._buffered_turn = BufferedTurn(
                            direction=obs_dir,
                            sharpness=sharpness,
                            estimated_time_to_entry=est_tte,
                            confidence=conf,
                        )
                        self._buffer_age_sec = 0.0
                        self._exit_aligned_streak = 0
            else:
                self._candidate_streak = 0

        # 2. Exit TURN_MEMORY_ACTIVE ONLY after consecutive trusted aligned frames in central corridor
        #    OR car has rotated past apex so dashes are already on the inside of the turn
        if self._buffered_turn is not None:
            turn_dir = self._buffered_turn.direction
            aligned_exit = (
                trusted_frame
                and num_dashes >= settings.TURN_MEMORY_EXIT_MIN_DASHES
                and abs(lat) <= settings.TURN_MEMORY_EXIT_MAX_LATERAL
                and abs(tip_x) <= settings.TURN_MEMORY_EXIT_CORRIDOR_NORM
                and abs(psi_near) <= settings.TURN_MEMORY_EXIT_MAX_SLOPE_RAD
                and abs(psi_far) <= settings.TURN_MEMORY_UPCOMING_SLOPE_RAD
            )
            overshot_inside = (
                trusted_frame
                and num_dashes >= settings.TURN_MEMORY_EXIT_MIN_DASHES
                and (lat * float(turn_dir)) <= -settings.TURN_MEMORY_EXIT_MAX_LATERAL
            )
            rich_center_lock = (
                self._executing
                and trusted_frame
                and num_dashes >= settings.STRAIGHT_HIGH_SPEED_MIN_DASHES
                and abs(lat) <= settings.TURN_MEMORY_EXIT_CORRIDOR_NORM
                and abs(psi_near) < settings.FULL_LOCK_SHARP_SLOPE_RAD
            )
            if overshot_inside:
                # Car has already rotated past the apex (lane center is now on the outside) -> consume stale turn
                self.reset()
                return TurnMemoryDecision(
                    executing=False,
                    wheel_override_pct=None,
                    speed_cap_factor=1.0,
                    upcoming_turn=None,
                    active_direction=0,
                )
            if aligned_exit:
                self._exit_aligned_streak += 1
                if self._exit_aligned_streak >= settings.TURN_MEMORY_EXIT_STREAK:
                    self.reset()
                    return TurnMemoryDecision(
                        executing=False,
                        wheel_override_pct=None,
                        speed_cap_factor=1.0,
                        upcoming_turn=None,
                        active_direction=0,
                    )
            elif rich_center_lock:
                # Yield blind override cleanly back to closed-loop tracking; keep turn queued
                self._executing = False
                self._exec_elapsed_sec = 0.0
                self._exit_aligned_streak = 0
            else:
                self._exit_aligned_streak = 0

        # 3. Engage & HOLD TRUE 100% FULL LOCK when dashes drop to 0-1 OR sparse edge-exit occurs
        sparse_or_lost = (not detected) or (num_dashes < settings.TURN_MEMORY_EXIT_MIN_DASHES)
        edge_exiting = False
        if self._buffered_turn is not None:
            turn_dir = float(self._buffered_turn.direction)
            sparse_edge = (
                num_dashes <= settings.TURN_MEMORY_EXIT_MIN_DASHES
                and (tip_x * turn_dir) >= settings.TURN_MEMORY_ACTIVE_EDGE_NORM
                and (lat * turn_dir) >= settings.TURN_MEMORY_EXIT_MAX_LATERAL
            )
            acute_near_turn = (
                (psi_near * turn_dir) >= settings.FULL_LOCK_SHARP_SLOPE_RAD
                and (lat * turn_dir) >= settings.TURN_MEMORY_EXIT_MAX_LATERAL
            )
            edge_exiting = sparse_edge or acute_near_turn

        if self._buffered_turn is not None and (sparse_or_lost or edge_exiting or self._executing):
            # Once latched into active execution, HOLD full lock until central exit dashes reappear!
            self._executing = True
            self._exec_elapsed_sec += safe_dt
            if self._exec_elapsed_sec <= settings.TURN_MEMORY_EXEC_MAX_SEC:
                wheel_pct = self._compute_execution_wheel(self._buffered_turn)
                return TurnMemoryDecision(
                    executing=True,
                    wheel_override_pct=wheel_pct,
                    speed_cap_factor=settings.TURN_MEMORY_EXEC_SPEED_FACTOR,
                    upcoming_turn=self._buffered_turn,
                    active_direction=self._buffered_turn.direction,
                )
            # Blind execution window exhausted -> hand over cleanly to SHORT_REVERSE_REACQUIRE
            last_dir = self._buffered_turn.direction
            self.reset()
            return TurnMemoryDecision(
                executing=False,
                wheel_override_pct=None,
                speed_cap_factor=1.0,
                upcoming_turn=None,
                active_direction=last_dir,
            )

        # 4. Age out buffered turn if car never entered it within TTL
        self._executing = False
        self._exec_elapsed_sec = 0.0
        if self._buffered_turn is not None:
            self._buffer_age_sec += safe_dt
            if self._buffer_age_sec > settings.TURN_MEMORY_BUFFER_TTL_SEC:
                self._buffered_turn = None
                self._buffer_age_sec = 0.0

        active_dir = self._buffered_turn.direction if self._buffered_turn is not None else 0
        return TurnMemoryDecision(
            executing=False,
            wheel_override_pct=None,
            speed_cap_factor=1.0,
            upcoming_turn=self._buffered_turn,
            active_direction=active_dir,
        )

    @staticmethod
    def _compute_execution_wheel(turn: BufferedTurn) -> float:
        """Command TRUE 0.0% (LEFT) or 100.0% (RIGHT) full steering lock during turn execution.

        input: turn (BufferedTurn)
        output: exact 0.0% or 100.0% full-lock steering wheel percentage
        """
        if turn.direction > 0:
            return settings.TURN_MEMORY_STEER_RIGHT_PCT
        return settings.TURN_MEMORY_STEER_LEFT_PCT
