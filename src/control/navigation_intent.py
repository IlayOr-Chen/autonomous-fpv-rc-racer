"""Multi-frame consensus navigation intent classifier with committed turn-lock and anti-reversal protection.

input: per-frame VisionResult geometry, TurnMemory state, and solid road boundary telemetry
output: NavigationIntentDecision reporting stabilized intent (STRAIGHT / TURN_RIGHT / TURN_LEFT), commitment lock, and confidence
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque

from src.config import settings
from src.vision.models import VisionResult


@dataclass(frozen=True)
class NavigationIntentDecision:
    """Stabilized high-level navigation decision produced by multi-frame multi-cue consensus.

    input: intent (str), direction (int), committed (bool), confidence (float), frame_score (float)
    output: immutable NavigationIntentDecision consumed by AutopilotController and TeslaOverlayRenderer
    """

    intent: str = settings.NAV_INTENT_STRAIGHT
    direction: int = 0
    committed: bool = False
    confidence: float = 1.0
    frame_score: float = 0.0


class NavigationIntentVoter:
    """Fuses slopes, bend lookahead, turn memory, and wall geometry over multiple frames to prevent 1-2 frame swerves.

    input: none
    output: stateful NavigationIntentVoter enforcing hysteresis-locked STRAIGHT / TURN_RIGHT / TURN_LEFT intent
    """

    def __init__(self) -> None:
        """Initialize rolling multi-frame evidence window and turn-commitment latch counters.

        input: none
        output: None
        """
        self._score_window: Deque[float] = deque(maxlen=settings.NAV_INTENT_WINDOW_FRAMES)
        self._active_dir: int = 0
        self._committed: bool = False
        self._enter_dir: int = 0
        self._enter_streak: int = 0
        self._exit_straight_streak: int = 0
        self._opposite_streak: int = 0
        self._blind_hold_frames: int = 0

    def reset(self) -> None:
        """Clear all rolling navigation history and active turn commitment state.

        input: none
        output: None
        """
        self._score_window.clear()
        self._active_dir = 0
        self._committed = False
        self._enter_dir = 0
        self._enter_streak = 0
        self._exit_straight_streak = 0
        self._opposite_streak = 0
        self._blind_hold_frames = 0

    @property
    def active_intent(self) -> str:
        """Return active high-level navigation intent label (STRAIGHT, TURN_RIGHT, or TURN_LEFT).

        input: none
        output: intent constant string from settings
        """
        if self._active_dir > 0:
            return settings.NAV_INTENT_TURN_RIGHT
        if self._active_dir < 0:
            return settings.NAV_INTENT_TURN_LEFT
        return settings.NAV_INTENT_STRAIGHT

    def update(
        self,
        vision: VisionResult,
        near_slope: float,
        far_slope: float,
        tm_direction: int,
        tm_executing: bool,
        queued_direction: int,
    ) -> NavigationIntentDecision:
        """Update multi-frame consensus intent from dashed-line geometry, turn memory, and wall clearance.

        input: vision (VisionResult), near_slope (float), far_slope (float), tm_direction (int), tm_executing (bool), queued_direction (int)
        output: stabilized NavigationIntentDecision with committed turn lock and anti-reversal state
        """
        num_dashes = len(vision.tracking.dashed_points)
        real_dashes = vision.near_dashed_valid and not vision.tracking.reconstructed_from_borders
        frame_score, urgent_wall_dir = self._compute_frame_evidence(
            vision=vision,
            near_slope=near_slope,
            far_slope=far_slope,
            num_dashes=num_dashes,
            real_dashes=real_dashes,
            tm_direction=tm_direction,
            tm_executing=tm_executing,
            queued_direction=queued_direction,
        )
        self._score_window.append(frame_score)
        mean_score = sum(self._score_window) / float(max(1, len(self._score_window)))

        if self._active_dir == 0:
            self._update_from_straight(
                vision=vision,
                num_dashes=num_dashes,
                real_dashes=real_dashes,
                frame_score=frame_score,
                mean_score=mean_score,
                urgent_wall_dir=urgent_wall_dir,
                tm_executing=tm_executing,
                tm_direction=tm_direction,
            )
        else:
            self._update_from_committed_turn(
                vision=vision,
                near_slope=near_slope,
                far_slope=far_slope,
                num_dashes=num_dashes,
                real_dashes=real_dashes,
                frame_score=frame_score,
            )

        intent_label = self.active_intent
        if self._active_dir == 0:
            conf = max(0.0, min(1.0, 1.0 - abs(mean_score)))
        else:
            aligned_mag = max(0.0, mean_score * float(self._active_dir))
            conf = max(
                settings.NAV_INTENT_MIN_CONFIDENCE,
                min(1.0, aligned_mag + settings.NAV_INTENT_MIN_CONFIDENCE),
            )
        return NavigationIntentDecision(
            intent=intent_label,
            direction=self._active_dir,
            committed=self._committed,
            confidence=conf,
            frame_score=frame_score,
        )

    @staticmethod
    def _compute_frame_evidence(
        vision: VisionResult,
        near_slope: float,
        far_slope: float,
        num_dashes: int,
        real_dashes: bool,
        tm_direction: int,
        tm_executing: bool,
        queued_direction: int,
    ) -> tuple[float, int]:
        """Compute signed single-frame directional turn evidence in [-1.0, +1.0] plus urgent wall direction.

        input: vision (VisionResult), near_slope (float), far_slope (float), num_dashes (int), real_dashes (bool), tm_direction (int), tm_executing (bool), queued_direction (int)
        output: tuple of (clamped_signed_score, urgent_wall_dir_in_-1_0_1)
        """
        votes: list[float] = []
        urgent_wall_dir = 0

        # 1. Genuine dashed-line slope & lookahead bend evidence:
        # Require >= 2 chained dashes so inter-dash slope is genuinely measurable (a single isolated blob NEVER votes!)
        if real_dashes and num_dashes >= settings.MIN_POINTS_FOR_SLOPE:
            blended_slope = (
                settings.NAV_INTENT_SLOPE_WEIGHT * near_slope
                + settings.NAV_INTENT_BEND_WEIGHT * far_slope
            )
            slope_vote = max(
                -1.0,
                min(1.0, blended_slope / max(settings.EPSILON_SAFE_DIV, settings.NAV_INTENT_SLOPE_NORM_RAD)),
            )
            bend_delta = vision.e_far - vision.e_near
            bend_vote = max(-1.0, min(1.0, bend_delta * settings.NAV_INTENT_BEND_GAIN))
            dash_vote = (
                settings.NAV_INTENT_SLOPE_WEIGHT * slope_vote
                + settings.NAV_INTENT_BEND_WEIGHT * bend_vote
            )
            votes.append(dash_vote)

        # 2. Predictive Turn Memory evidence (active or queued)
        if tm_executing and tm_direction != 0:
            votes.append(float(tm_direction) * settings.NAV_INTENT_TM_EXEC_VOTE)
        elif queued_direction != 0:
            votes.append(float(queued_direction) * settings.NAV_INTENT_TM_QUEUE_VOTE)

        # 3. Solid front-wall & open-corridor geometric evidence
        if vision.boundary_visible and vision.front_wall_distance_norm < settings.NAV_INTENT_WALL_DIST_TRIGGER:
            wall_dir = 0
            if vision.boundary.boundary_side == settings.BOUNDARY_SIDE_LEFT:
                wall_dir = 1
            elif vision.boundary.boundary_side == settings.BOUNDARY_SIDE_RIGHT:
                wall_dir = -1
            if abs(vision.open_corridor_bias) >= settings.NAV_INTENT_OPEN_BIAS_DEADBAND:
                open_dir = 1 if vision.open_corridor_bias > 0.0 else -1
                if wall_dir == 0:
                    wall_dir = open_dir
                votes.append(float(open_dir) * settings.NAV_INTENT_OPEN_BIAS_VOTE)
            if wall_dir != 0:
                votes.append(float(wall_dir) * settings.NAV_INTENT_WALL_VOTE)
                if vision.front_wall_distance_norm < settings.NAV_INTENT_URGENT_WALL_DIST_NORM:
                    urgent_wall_dir = wall_dir

        if not votes:
            return (0.0, urgent_wall_dir)
        raw_score = sum(votes) / float(len(votes))
        return (max(-1.0, min(1.0, raw_score)), urgent_wall_dir)

    def _update_from_straight(
        self,
        vision: VisionResult,
        num_dashes: int,
        real_dashes: bool,
        frame_score: float,
        mean_score: float,
        urgent_wall_dir: int,
        tm_executing: bool,
        tm_direction: int,
    ) -> None:
        """Transition from STRAIGHT to committed TURN_LEFT/TURN_RIGHT only on verified multi-frame consensus.

        input: vision (VisionResult), num_dashes (int), real_dashes (bool), frame_score (float), mean_score (float), urgent_wall_dir (int), tm_executing (bool), tm_direction (int)
        output: None
        """
        cand_dir = 0
        if tm_executing and tm_direction != 0:
            cand_dir = tm_direction
        elif urgent_wall_dir != 0:
            cand_dir = urgent_wall_dir
        elif abs(frame_score) >= settings.NAV_INTENT_ENTER_SCORE_THRESHOLD and (
            mean_score * frame_score >= 0.0
        ):
            cand_dir = 1 if frame_score > 0.0 else -1

        # Never commit into a turn direction when >= 2 verified dashes show an active opposite S-curve reversal
        if (
            cand_dir != 0
            and real_dashes
            and num_dashes >= settings.MIN_POINTS_FOR_SLOPE
            and (vision.e_near * float(cand_dir)) <= -settings.NAV_COMMIT_HEAVY_OVERSHOOT_ERR
            and (vision.near_slope * float(cand_dir)) <= -settings.APEX_HUG_MIN_SLOPE_RAD
        ):
            cand_dir = 0

        if cand_dir == 0:
            self._enter_dir = 0
            self._enter_streak = 0
            return

        if cand_dir == self._enter_dir:
            self._enter_streak += 1
        else:
            self._enter_dir = cand_dir
            self._enter_streak = 1

        required = (
            settings.NAV_INTENT_URGENT_CONFIRM_FRAMES
            if (urgent_wall_dir == cand_dir or (tm_executing and tm_direction == cand_dir))
            else settings.NAV_INTENT_ENTER_CONFIRM_FRAMES
        )
        if self._enter_streak >= required:
            self._active_dir = cand_dir
            self._committed = True
            self._exit_straight_streak = 0
            self._opposite_streak = 0
            self._blind_hold_frames = 0

    def _update_from_committed_turn(
        self,
        vision: VisionResult,
        near_slope: float,
        far_slope: float,
        num_dashes: int,
        real_dashes: bool,
        frame_score: float,
    ) -> None:
        """Hold committed turn direction until multi-frame straight near+far completion or verified S-curve reversal.

        input: vision (VisionResult), near_slope (float), far_slope (float), num_dashes (int), real_dashes (bool), frame_score (float)
        output: None
        """
        # Hold committed turn strictly until >= 2 real chained dashes exist (single stray blob NEVER releases turn!)
        if not real_dashes or num_dashes < settings.MIN_POINTS_FOR_SLOPE:
            self._exit_straight_streak = 0
            self._opposite_streak = 0
            self._blind_hold_frames += 1
            if self._blind_hold_frames > settings.NAV_INTENT_MAX_BLIND_HOLD_FRAMES:
                self._active_dir = 0
                self._committed = False
                self._blind_hold_frames = 0
            return

        self._blind_hold_frames = 0
        # Release on heavy inside-apex overshoot ONLY when far dashes are no longer curving strongly in active_dir
        # (prevents premature lock drop mid-turn when slightly inside the dashes while the corner continues ahead)
        far_still_curving_in_dir = (
            (vision.e_far * float(self._active_dir)) >= settings.CORNER_ACTIVE_FAR_ERR_THRESHOLD
            or (far_slope * float(self._active_dir)) >= settings.CORNER_ACTIVE_SLOPE_THRESHOLD_RAD
        )
        if (
            not far_still_curving_in_dir
            and (vision.e_near * float(self._active_dir)) <= -settings.NAV_COMMIT_HEAVY_OVERSHOOT_ERR
        ):
            self._active_dir = 0
            self._committed = False
            self._exit_straight_streak = 0
            self._opposite_streak = 0
            return

        # Require BOTH near AND far dashes to be straight & low-curvature so 180-deg back-to-back hairpins
        # NEVER prematurely straighten or accelerate during a brief curvature dip between the two 90-deg halves!
        is_aligned_straight = (
            num_dashes >= settings.MIN_POINTS_FOR_SLOPE
            and abs(near_slope) <= settings.NAV_INTENT_EXIT_MAX_SLOPE_RAD
            and abs(far_slope) <= settings.TURN_EXIT_MAX_FAR_SLOPE_RAD
            and abs(vision.slope.curvature) <= settings.TURN_EXIT_MAX_CURVATURE
            and abs(vision.e_near) <= settings.NAV_INTENT_EXIT_MAX_LAT_ERR
            and abs(vision.e_far) <= settings.TURN_EXIT_MAX_FAR_ERR
            and vision.confidence >= settings.NAV_INTENT_MIN_CONFIDENCE
        )
        if is_aligned_straight:
            self._exit_straight_streak += 1
            self._opposite_streak = 0
            if self._exit_straight_streak >= settings.NAV_INTENT_EXIT_STRAIGHT_FRAMES:
                self._active_dir = 0
                self._committed = False
                self._exit_straight_streak = 0
            return

        self._exit_straight_streak = 0
        opp_dir = -self._active_dir
        is_verified_opposite = (
            num_dashes >= settings.MIN_POINTS_FOR_SLOPE
            and vision.confidence >= settings.NAV_INTENT_MIN_CONFIDENCE
            and (frame_score * float(opp_dir)) >= settings.NAV_INTENT_S_CURVE_MIN_SCORE
        )
        if is_verified_opposite:
            self._opposite_streak += 1
            if self._opposite_streak >= settings.NAV_INTENT_S_CURVE_FLIP_FRAMES:
                self._active_dir = opp_dir
                self._committed = True
                self._opposite_streak = 0
        else:
            self._opposite_streak = 0

    @staticmethod
    def apply_anti_reversal_clamp(
        wheel_pct: float,
        decision: NavigationIntentDecision,
        vision: VisionResult,
    ) -> float:
        """Prevent abrupt opposite-direction wheel flips mid-committed-turn while preserving inner-wall safety.

        input: wheel_pct (float), decision (NavigationIntentDecision), vision (VisionResult)
        output: anti-reversal clamped wheel percentage in [0.0, 100.0]
        """
        if not decision.committed or decision.direction == 0:
            return wheel_pct
        # Only >= 2 real chained dashes can verify inside-apex overshoot; a single stray blob (DASH x1) NEVER flips LOCK!
        has_clear_dashes = (
            vision.near_dashed_valid
            and not vision.tracking.reconstructed_from_borders
            and len(vision.tracking.dashed_points) >= settings.MIN_POINTS_FOR_SLOPE
        )
        if (
            has_clear_dashes
            and (vision.e_far * float(decision.direction)) < settings.CORNER_ACTIVE_FAR_ERR_THRESHOLD
            and (vision.e_near * float(decision.direction)) <= -settings.BOUNDARY_OVERSHOOT_RELEASE_ERR
        ):
            return wheel_pct
        left_x = vision.boundary.left_border_x_norm
        right_x = vision.boundary.right_border_x_norm
        both_borders_ordered = (
            left_x is not None and right_x is not None and left_x < right_x
        )
        if decision.direction > 0:
            # Committed TURN_RIGHT: forbid sharp LEFT flips unless BOTH borders confirm right inner wall is critical
            right_wall_critical = (
                vision.boundary_visible
                and both_borders_ordered
                and right_x is not None
                and right_x < settings.NAV_COMMIT_WALL_ESCAPE_MARGIN
            )
            min_right = (
                settings.NAV_COMMIT_VISIBLE_MIN_RIGHT_WHEEL_PCT
                if has_clear_dashes
                else settings.NAV_COMMIT_MIN_RIGHT_WHEEL_PCT
            )
            if not right_wall_critical and wheel_pct < min_right:
                return min_right
        else:
            # Committed TURN_LEFT: forbid sharp RIGHT flips unless BOTH borders confirm left inner wall is critical
            left_wall_critical = (
                vision.boundary_visible
                and both_borders_ordered
                and left_x is not None
                and (-left_x) < settings.NAV_COMMIT_WALL_ESCAPE_MARGIN
            )
            max_left = (
                settings.NAV_COMMIT_VISIBLE_MAX_LEFT_WHEEL_PCT
                if has_clear_dashes
                else settings.NAV_COMMIT_MAX_LEFT_WHEEL_PCT
            )
            if not left_wall_critical and wheel_pct > max_left:
                return max_left
        return wheel_pct
