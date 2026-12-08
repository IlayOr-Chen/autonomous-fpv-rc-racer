"""Bottom-up horizontal strip lane tracker with adjacent-lane rejection.

Description:
    Tracks left solid border, dashed center line, and right solid border
    simultaneously from the bottom of the ROI (closest to the car) upward.
    Anchoring from the bottom and enforcing perspective corridor bounds
    prevents distant parallel lanes on the mat from hijacking steering, while
    single-border inference and turn-memory fallback preserve smooth tracking
    through sharp 90-degree corners and U-turn hairpins.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import settings
from src.vision.models import LaneTrackingResult, PreprocessOutput, StripObservation


ClassifiedRun = Tuple[float, float, str]


class BottomUpLaneTracker:
    """Tracks the active lane bottom-up across horizontal ROI strips.

    Description:
        Maintains temporal anchor continuity, dynamic perspective lane-width
        estimation, 3-feature fusion (left border + center dash + right border),
        polynomial/polyline smoothing, and blind-corner turn memory.
    """

    def __init__(self) -> None:
        """Initialize temporal tracking state and turn-memory buffers.

        Description:
            Starts unanchored until the first frame establishes lane center and
            width baselines.

        Args:
            None.

        Returns:
            None.
        """
        self._last_anchor_x: Optional[float] = None
        self._last_center_points: List[Tuple[int, int]] = []
        self._last_left_boundary: List[Tuple[int, int]] = []
        self._last_right_boundary: List[Tuple[int, int]] = []
        self._blind_frames: int = 0
        self._learned_bottom_half_w: Optional[float] = None
        self._last_known_lane_side: float = 0.0

    def reset(self) -> None:
        """Reset all temporal smoothing and turn-memory history.

        Description:
            Should be invoked when switching videos, restarting simulation, or
            changing track themes.

        Args:
            None.

        Returns:
            None.
        """
        self._last_anchor_x = None
        self._last_center_points = []
        self._last_left_boundary = []
        self._last_right_boundary = []
        self._blind_frames = 0
        self._learned_bottom_half_w = None
        self._last_known_lane_side = 0.0

    def track(
        self,
        pre: PreprocessOutput,
        frame_width: int,
    ) -> LaneTrackingResult:
        """Track the active lane bottom-up from a preprocessed marking mask.

        Description:
            Scans ``NUM_TRACKING_STRIPS`` horizontal bands from bottom to top,
            extracts valid marking runs, matches them against predicted
            left/center/right corridors, fuses them into lane centers, fits a
            smooth trajectory, and falls back gracefully to turn memory when a
            sharp hairpin briefly obscures lane lines.

        Args:
            pre (PreprocessOutput): Output of ``ColorAgnosticPreprocessor``.
            frame_width (int): Full frame width in pixels.

        Returns:
            LaneTrackingResult: Smoothed lane center, boundaries, and confidence.
        """
        marking_mask = pre.marking_mask
        road_mask = pre.road_mask
        roi_h, roi_w = marking_mask.shape[:2]
        scale_x = pre.scale_x
        scale_y = pre.scale_y
        num_strips = settings.NUM_TRACKING_STRIPS

        # Strictly focus on near-to-mid field by ignoring the distant top band of the ROI
        active_top_y = int(round(float(roi_h) * settings.FAR_FIELD_IGNORE_TOP_RATIO))
        active_h = max(num_strips, roi_h - active_top_y)
        strip_h = max(1.0, float(active_h) / float(num_strips))

        # Connected-component analysis on active marking mask to distinguish
        # short broken center dashes from long unbroken solid outer borders
        active_markings = marking_mask[active_top_y:roi_h, 0:roi_w]
        _, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(
            active_markings,
            connectivity=settings.CONNECTED_COMPONENTS_CONNECTIVITY,
        )

        # Anchor bottom strip near previous lane center (scaled to working width)
        default_center = float(roi_w) * 0.5
        pred_center = (
            (self._last_anchor_x / scale_x)
            if self._last_anchor_x is not None
            else default_center
        )
        base_bottom_half_w = (
            (self._learned_bottom_half_w / scale_x)
            if self._learned_bottom_half_w is not None
            else float(roi_w) * settings.PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO
        )
        top_half_w = float(roi_w) * settings.PERSPECTIVE_TOP_HALF_WIDTH_RATIO

        observations: List[StripObservation] = []
        dashed_points: List[Tuple[int, int]] = []
        running_dx: float = 0.0
        measured_bottom_half_widths: List[float] = []

        for strip_idx in range(num_strips):
            # Bottom-to-top strip indexing: strip_idx=0 is closest to the car
            y1_roi = int(round(roi_h - strip_idx * strip_h))
            y0_roi = max(active_top_y, int(round(roi_h - (strip_idx + 1) * strip_h)))
            if y1_roi <= y0_roi:
                continue

            progress = float(strip_idx) / float(max(1, num_strips - 1))
            expected_half_w = base_bottom_half_w * (1.0 - progress) + top_half_w * progress
            y_center_work = (float(y0_roi) + float(y1_roi)) * 0.5
            y_center_full = pre.roi_y_start + int(round(y_center_work * scale_y))

            strip_slice = marking_mask[y0_roi:y1_roi, 0:roi_w]
            road_slice = road_mask[y0_roi:y1_roi, 0:roi_w]
            label_slice = comp_labels[y0_roi - active_top_y : y1_roi - active_top_y, 0:roi_w]
            runs = self._extract_classified_runs(
                strip_mask=strip_slice,
                road_strip=road_slice,
                label_strip=label_slice,
                comp_stats=comp_stats,
                active_roi_h=active_h,
                frame_width=roi_w,
            )
            if not runs:
                pred_center = self._advance_prediction(pred_center, running_dx, roi_w)
                continue

            matched = self._match_strip_features(
                runs=runs,
                pred_center=pred_center,
                expected_half_w=expected_half_w,
                frame_width=roi_w,
                is_bottom_zone=(strip_idx < settings.BOTTOM_ZONE_STRIP_COUNT),
            )
            if matched is None:
                pred_center = self._advance_prediction(pred_center, running_dx, roi_w)
                continue

            left_x, dash_x, right_x, fused_center, used_half_w, conf = matched

            # Enforce tight maximum horizontal step jump between consecutive strips
            if observations:
                prev_center_work = observations[-1].center_x / scale_x
                max_shift = float(roi_w) * settings.MAX_STRIP_STEP_SHIFT_RATIO
                step_delta = fused_center - prev_center_work
                if abs(step_delta) > max_shift * settings.MAX_STEP_JUMP_MULTIPLIER:
                    pred_center = self._advance_prediction(pred_center, running_dx, roi_w)
                    continue
                dx_alpha = settings.RUNNING_DX_SMOOTHING_ALPHA
                running_dx = (1.0 - dx_alpha) * running_dx + dx_alpha * float(
                    np.clip(step_delta, -max_shift, max_shift)
                )

            if (
                left_x is not None
                and right_x is not None
                and strip_idx < settings.WIDTH_LEARNING_STRIP_LIMIT
            ):
                inferred_bottom_hw = (right_x - left_x) * 0.5 / max(
                    settings.PERSPECTIVE_WIDTH_DECAY_MIN,
                    1.0 - progress * settings.PERSPECTIVE_WIDTH_DECAY_SLOPE,
                )
                min_hw = float(roi_w) * settings.MIN_LANE_WIDTH_RATIO * 0.5
                max_hw = float(roi_w) * settings.MAX_LANE_WIDTH_RATIO * 0.5
                measured_bottom_half_widths.append(
                    float(np.clip(inferred_bottom_hw, min_hw, max_hw)) * scale_x
                )

            # Scale matched working-resolution coordinates cleanly back to display frame space
            obs = StripObservation(
                y_full=y_center_full,
                left_x=(left_x * scale_x) if left_x is not None else None,
                dash_x=(dash_x * scale_x) if dash_x is not None else None,
                right_x=(right_x * scale_x) if right_x is not None else None,
                center_x=fused_center * scale_x,
                estimated_half_width=used_half_w * scale_x,
                confidence=conf,
            )
            observations.append(obs)
            if dash_x is not None:
                dashed_points.append((int(round(dash_x * scale_x)), y_center_full))

            pred_center = self._advance_prediction(fused_center, running_dx, roi_w)

        if measured_bottom_half_widths:
            median_hw = float(np.median(measured_bottom_half_widths))
            if self._learned_bottom_half_w is None:
                self._learned_bottom_half_w = median_hw
            else:
                self._learned_bottom_half_w = (
                    (1.0 - settings.LANE_SMOOTHING_ALPHA) * self._learned_bottom_half_w
                    + settings.LANE_SMOOTHING_ALPHA * median_hw
                )

        if len(observations) < settings.MIN_POINTS_FOR_SLOPE:
            return self._build_turn_memory_fallback(frame_width)

        self._blind_frames = 0
        raw_center_pts, raw_left_pts, raw_right_pts = self._fit_smooth_trajectories(
            observations=observations,
            frame_width=frame_width,
        )
        smoothed_center = self._blend_points(self._last_center_points, raw_center_pts)
        smoothed_left = self._blend_points(self._last_left_boundary, raw_left_pts)
        smoothed_right = self._blend_points(self._last_right_boundary, raw_right_pts)

        # Update temporal anchor and lane-side memory from bottom-most smoothed center point
        bottom_x = float(smoothed_center[0][0])
        if self._last_anchor_x is None:
            self._last_anchor_x = bottom_x
        else:
            self._last_anchor_x = (
                (1.0 - settings.LANE_SMOOTHING_ALPHA) * self._last_anchor_x
                + settings.LANE_SMOOTHING_ALPHA * bottom_x
            )

        frame_mid = float(frame_width) * 0.5
        bottom_half_w = max(
            settings.MIN_RECONSTRUCTED_HALF_WIDTH_PX,
            float(observations[0].estimated_half_width),
        )
        near_border_proximity = float(
            min(settings.MAX_BORDER_PROXIMITY_METRIC, abs(bottom_x - frame_mid) / bottom_half_w)
        )
        if abs(bottom_x - frame_mid) > settings.MIN_RECONSTRUCTED_HALF_WIDTH_PX:
            self._last_known_lane_side = 1.0 if bottom_x > frame_mid else -1.0

        self._last_center_points = smoothed_center
        self._last_left_boundary = smoothed_left
        self._last_right_boundary = smoothed_right

        coverage = float(len(observations)) / float(num_strips)
        mean_strip_conf = float(np.mean([o.confidence for o in observations]))
        overall_conf = float(
            np.clip(
                settings.CONFIDENCE_COVERAGE_WEIGHT * coverage
                + settings.CONFIDENCE_STRIP_WEIGHT * mean_strip_conf,
                0.0,
                1.0,
            )
        )

        return LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=overall_conf,
            center_points=smoothed_center,
            left_boundary=smoothed_left,
            right_boundary=smoothed_right,
            dashed_points=dashed_points,
            observations=observations,
            near_border_proximity=near_border_proximity,
            last_known_lane_side=self._last_known_lane_side,
        )

    @staticmethod
    def _extract_classified_runs(
        strip_mask: np.ndarray,
        road_strip: np.ndarray,
        label_strip: np.ndarray,
        comp_stats: np.ndarray,
        active_roi_h: int,
        frame_width: int,
    ) -> List[ClassifiedRun]:
        """Extract horizontal marking runs classified as dashed center vs. solid outer borders.

        Description:
            Projects the binary strip vertically to find valid horizontal runs,
            then classifies each run color-agnostically using TWO physical cues:
              1. Connected-component vertical continuity: broken short segments
                 (``span_ratio <= DASH_COMPONENT_MAX_HEIGHT_RATIO``) vs. long
                 unbroken solid borders (``span_ratio >= SOLID_COMPONENT_MIN_HEIGHT_RATIO``).
              2. Left/right ``road_mask`` flank symmetry: center dashes sit
                 between drivable road surface on BOTH sides, whereas solid
                 outer borders have road surface on one flank and off-track
                 background on the opposite flank.

        Args:
            strip_mask (np.ndarray): Binary uint8 slice of one horizontal strip.
            road_strip (np.ndarray): Binary uint8 isolated road-mat slice for this strip.
            label_strip (np.ndarray): Connected-component label slice matching ``strip_mask``.
            comp_stats (np.ndarray): Component statistics from ``connectedComponentsWithStats``.
            active_roi_h (int): Height of the active near-to-mid ROI in pixels.
            frame_width (int): Working width of the ROI in pixels.

        Returns:
            List[ClassifiedRun]: Filtered ``(center_x, width, role)`` tuples.
        """
        strip_h, strip_w = strip_mask.shape[:2]
        min_active_rows = max(1, int(round(strip_h * settings.STRIP_ACTIVE_ROW_FRACTION)))
        col_counts = np.count_nonzero(strip_mask, axis=0)
        active = col_counts >= min_active_rows

        if not np.any(active):
            return []

        padded = np.concatenate(([False], active, [False]))
        transitions = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)

        max_run_w = float(frame_width) * settings.MAX_RUN_WIDTH_RATIO
        probe_in = max(1, int(round(float(frame_width) * settings.ROAD_FLANK_PROBE_INNER_RATIO)))
        probe_out = max(
            probe_in + 2,
            int(round(float(frame_width) * settings.ROAD_FLANK_PROBE_OUTER_RATIO)),
        )
        road_col_frac = np.mean(road_strip > 0, axis=0)
        denom_h = float(max(1, active_roi_h))

        runs: List[ClassifiedRun] = []
        for s_idx, e_idx in zip(starts, ends):
            width = float(e_idx - s_idx)
            if not (settings.MIN_RUN_WIDTH_PX <= width <= max_run_w):
                continue

            center_x = (float(s_idx) + float(e_idx - 1)) * 0.5

            # 1. Connected-component longitudinal vertical span ratio
            run_labels = label_strip[:, int(s_idx) : int(e_idx)]
            pos_labels = run_labels[run_labels > 0]
            if pos_labels.size > 0:
                unique_lbls = np.unique(pos_labels)
                max_comp_h = max(int(comp_stats[int(lbl), cv2.CC_STAT_HEIGHT]) for lbl in unique_lbls)
                span_ratio = float(max_comp_h) / denom_h
            else:
                span_ratio = 0.0

            # 2. Left vs. right road-surface flank coverage
            left_x0 = max(0, int(s_idx) - probe_out)
            left_x1 = max(0, int(s_idx) - probe_in)
            right_x0 = min(strip_w, int(e_idx) + probe_in)
            right_x1 = min(strip_w, int(e_idx) + probe_out)

            left_road = (
                float(np.mean(road_col_frac[left_x0:left_x1]))
                if left_x1 > left_x0
                else 0.0
            )
            right_road = (
                float(np.mean(road_col_frac[right_x0:right_x1]))
                if right_x1 > right_x0
                else 0.0
            )
            flank_diff = right_road - left_road

            # Classify role strictly: solid borders can NEVER be mistaken for center dashes
            if flank_diff >= settings.ROAD_FLANK_ASYMMETRY_THRESHOLD:
                role = settings.RUN_ROLE_SOLID_LEFT
            elif flank_diff <= -settings.ROAD_FLANK_ASYMMETRY_THRESHOLD:
                role = settings.RUN_ROLE_SOLID_RIGHT
            elif span_ratio >= settings.SOLID_COMPONENT_MIN_HEIGHT_RATIO:
                role = settings.RUN_ROLE_SOLID_UNKNOWN
            elif (
                span_ratio <= settings.DASH_COMPONENT_MAX_HEIGHT_RATIO
                and min(left_road, right_road) >= settings.ROAD_FLANK_BOTH_MIN_RATIO
            ):
                role = settings.RUN_ROLE_DASH
            else:
                role = settings.RUN_ROLE_SOLID_UNKNOWN

            runs.append((center_x, width, role))
        return runs

    @staticmethod
    def _match_strip_features(
        runs: List[ClassifiedRun],
        pred_center: float,
        expected_half_w: float,
        frame_width: int,
        is_bottom_zone: bool,
    ) -> Optional[Tuple[Optional[float], Optional[float], Optional[float], float, float, float]]:
        """Match classified horizontal runs strictly to dashed center and solid borders.

        Description:
            Enforces the strict edge-rejection rule: solid outer borders
            (``SOLID_LEFT_BORDER``, ``SOLID_RIGHT_BORDER``, ``SOLID_BORDER``)
            are NEVER assigned as the center dashed line. If the car sits right
            on top of an outer border, that border is matched to its true side
            (left or right) and the target center is shifted inward by half a
            lane width so the car immediately steers back onto the dashed center.

        Args:
            runs (List[ClassifiedRun]): Candidate ``(cx, width, role)`` runs.
            pred_center (float): Predicted lane center x for this strip.
            expected_half_w (float): Expected perspective lane half-width.
            frame_width (int): Working frame width in pixels.
            is_bottom_zone (bool): Slightly wider initial lock tolerance near car.

        Returns:
            Optional[Tuple[Optional[float], Optional[float], Optional[float], float, float, float]]:
                ``(left_x, dash_x, right_x, fused_center, half_w, confidence)``
                or None if no runs fall inside the active lane corridor.
        """
        zone_boost = settings.BOTTOM_ZONE_TOLERANCE_BOOST if is_bottom_zone else 1.0
        center_tol = float(frame_width) * settings.CENTER_SEARCH_TOLERANCE_RATIO * zone_boost
        border_tol = float(frame_width) * settings.BORDER_SEARCH_TOLERANCE_RATIO * zone_boost
        dash_priority_tol = center_tol * settings.DASH_PRIORITY_SEARCH_MULTIPLIER
        min_lane_w = float(frame_width) * settings.MIN_LANE_WIDTH_RATIO
        max_lane_w = float(frame_width) * settings.MAX_LANE_WIDTH_RATIO

        # 0. Priority Check: symmetric (left_border, DASH, right_border) triplet!
        if len(runs) >= settings.TRIPLET_MIN_RUNS:
            best_triplet: Optional[Tuple[float, float, float, float]] = None
            best_score = float("inf")
            for i_l in range(len(runs) - 2):
                lx_cand, _, l_role = runs[i_l]
                if l_role == settings.RUN_ROLE_SOLID_RIGHT:
                    continue
                for i_r in range(i_l + 2, len(runs)):
                    rx_cand, _, r_role = runs[i_r]
                    if r_role == settings.RUN_ROLE_SOLID_LEFT:
                        continue
                    span = rx_cand - lx_cand
                    if not (min_lane_w <= span <= max_lane_w):
                        continue
                    expected_full_w = 2.0 * expected_half_w
                    if not (
                        settings.TRIPLET_MIN_WIDTH_FACTOR * expected_full_w
                        <= span
                        <= settings.TRIPLET_MAX_WIDTH_FACTOR * expected_full_w
                    ):
                        continue
                    mid = 0.5 * (lx_cand + rx_cand)
                    if abs(mid - pred_center) > center_tol * settings.TRIPLET_MID_TOLERANCE_MULTIPLIER:
                        continue
                    for i_c in range(i_l + 1, i_r):
                        cx_cand, _, c_role = runs[i_c]
                        # Center member of triplet MUST be a genuine broken center dash
                        if c_role != settings.RUN_ROLE_DASH:
                            continue
                        if abs(cx_cand - pred_center) > dash_priority_tol:
                            continue
                        sym_err = abs(cx_cand - mid) / span
                        if sym_err > settings.TRIPLET_SYMMETRY_TOLERANCE:
                            continue
                        score = (
                            abs(cx_cand - pred_center)
                            + settings.TRIPLET_MID_SCORE_WEIGHT * abs(mid - pred_center)
                        )
                        if score < best_score:
                            best_score = score
                            best_triplet = (lx_cand, cx_cand, rx_cand, 0.5 * span)

            if best_triplet is not None:
                lx_t, cx_t, rx_t, hw_t = best_triplet
                border_mid = 0.5 * (lx_t + rx_t)
                fused = (
                    settings.CENTER_FUSION_WEIGHT * cx_t
                    + (1.0 - settings.CENTER_FUSION_WEIGHT) * border_mid
                )
                return (lx_t, cx_t, rx_t, fused, hw_t, 1.0)

        pred_left = pred_center - expected_half_w
        pred_right = pred_center + expected_half_w
        used_indices: set[int] = set()

        def _pick_nearest_with_roles(
            target_x: float,
            tol: float,
            allowed_roles: Tuple[str, ...],
        ) -> Optional[Tuple[int, float]]:
            """Select the closest unused run whose role is in ``allowed_roles``.

            Description:
                Enforces strict role gating so solid outer borders can never be
                selected as the dashed center line and vice versa.

            Args:
                target_x (float): Predicted x-coordinate for the target feature.
                tol (float): Maximum allowed horizontal distance in pixels.
                allowed_roles (Tuple[str, ...]): Permitted run classification tags.

            Returns:
                Optional[Tuple[int, float]]: ``(run_index, center_x)`` or None.
            """
            best_idx: Optional[int] = None
            best_dist = tol
            best_x = 0.0
            for idx, (cx, _, role) in enumerate(runs):
                if idx in used_indices or role not in allowed_roles:
                    continue
                dist = abs(cx - target_x)
                if dist <= best_dist:
                    best_dist = dist
                    best_idx = idx
                    best_x = cx
            if best_idx is None:
                return None
            return (best_idx, best_x)

        # 1. STRICT DASH PRIORITY: only true DASH runs may match the center dashed line!
        dash_match = _pick_nearest_with_roles(
            pred_center,
            dash_priority_tol,
            (settings.RUN_ROLE_DASH,),
        )
        dash_x: Optional[float] = None
        if dash_match is not None:
            used_indices.add(dash_match[0])
            dash_x = dash_match[1]
            pred_left = dash_x - expected_half_w
            pred_right = dash_x + expected_half_w

        # 2. Match solid left & right borders strictly on their respective sides.
        #    When no dash is visible and the car drifted onto a solid outer border,
        #    explicitly detect SOLID_LEFT_BORDER or SOLID_RIGHT_BORDER even near center
        #    and shift the target trajectory INWARD into the road!
        min_dash_offset = expected_half_w * settings.BORDER_MIN_OFFSET_FROM_DASH_RATIO
        left_roles = (settings.RUN_ROLE_SOLID_LEFT, settings.RUN_ROLE_SOLID_UNKNOWN)
        right_roles = (settings.RUN_ROLE_SOLID_RIGHT, settings.RUN_ROLE_SOLID_UNKNOWN)

        left_match = _pick_nearest_with_roles(pred_left, border_tol, left_roles)
        if left_match is None and dash_x is None:
            # Edge-rejection: car sitting near/on the LEFT solid border
            left_match = _pick_nearest_with_roles(
                pred_center,
                dash_priority_tol,
                (settings.RUN_ROLE_SOLID_LEFT,),
            )

        left_x: Optional[float] = None
        if left_match is not None:
            candidate_left = left_match[1]
            if dash_x is None or candidate_left < (dash_x - min_dash_offset):
                used_indices.add(left_match[0])
                left_x = candidate_left

        right_match = _pick_nearest_with_roles(pred_right, border_tol, right_roles)
        if right_match is None and dash_x is None:
            # Edge-rejection: car sitting near/on the RIGHT solid border
            right_match = _pick_nearest_with_roles(
                pred_center,
                dash_priority_tol,
                (settings.RUN_ROLE_SOLID_RIGHT,),
            )

        right_x: Optional[float] = None
        if right_match is not None:
            candidate_right = right_match[1]
            if dash_x is None or candidate_right > (dash_x + min_dash_offset):
                used_indices.add(right_match[0])
                right_x = candidate_right

        # Sanity check when both borders matched: enforce realistic lane width
        if left_x is not None and right_x is not None:
            span = right_x - left_x
            if not (min_lane_w <= span <= max_lane_w):
                # Keep whichever border is closer to its prediction
                if abs(left_x - pred_left) <= abs(right_x - pred_right):
                    right_x = None
                else:
                    left_x = None

        # 3. Fuse visible features into strip center + confidence
        used_half_w = expected_half_w
        if dash_x is not None and left_x is not None and right_x is not None:
            border_mid = 0.5 * (left_x + right_x)
            fused = (
                settings.CENTER_FUSION_WEIGHT * dash_x
                + (1.0 - settings.CENTER_FUSION_WEIGHT) * border_mid
            )
            used_half_w = 0.5 * (right_x - left_x)
            return (left_x, dash_x, right_x, fused, used_half_w, 1.0)

        if left_x is not None and right_x is not None:
            fused = 0.5 * (left_x + right_x)
            used_half_w = 0.5 * (right_x - left_x)
            return (left_x, None, right_x, fused, used_half_w, settings.STRIP_CONF_TWO_BORDERS)

        if dash_x is not None and left_x is not None:
            inferred = left_x + expected_half_w
            fused = (
                settings.SINGLE_BORDER_CENTER_WEIGHT * dash_x
                + (1.0 - settings.SINGLE_BORDER_CENTER_WEIGHT) * inferred
            )
            return (left_x, dash_x, None, fused, expected_half_w, settings.STRIP_CONF_DASH_AND_BORDER)

        if dash_x is not None and right_x is not None:
            inferred = right_x - expected_half_w
            fused = (
                settings.SINGLE_BORDER_CENTER_WEIGHT * dash_x
                + (1.0 - settings.SINGLE_BORDER_CENTER_WEIGHT) * inferred
            )
            return (None, dash_x, right_x, fused, expected_half_w, settings.STRIP_CONF_DASH_AND_BORDER)

        if dash_x is not None:
            return (None, dash_x, None, dash_x, expected_half_w, settings.STRIP_CONF_DASH_ONLY)

        if left_x is not None:
            return (
                left_x,
                None,
                None,
                left_x + expected_half_w,
                expected_half_w,
                settings.STRIP_CONF_SINGLE_BORDER,
            )

        if right_x is not None:
            return (
                None,
                None,
                right_x,
                right_x - expected_half_w,
                expected_half_w,
                settings.STRIP_CONF_SINGLE_BORDER,
            )

        return None

    @staticmethod
    def _advance_prediction(
        current_x: float,
        running_dx: float,
        frame_width: int,
    ) -> float:
        """Advance predicted strip center x using damped trend within frame bounds.

        Description:
            Projects the corridor upward into the next strip while clamping so
            predictions remain inside the image horizontal span.

        Args:
            current_x (float): Current strip center x-coordinate.
            running_dx (float): Smoothed horizontal shift per strip.
            frame_width (int): Full frame width in pixels.

        Returns:
            float: Clamped predicted x-coordinate for the next upper strip.
        """
        return float(np.clip(current_x + running_dx, 0.0, float(frame_width - 1)))

    @staticmethod
    def _fit_smooth_trajectories(
        observations: List[StripObservation],
        frame_width: int,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Fit smooth center and left/right drivable boundary curves from strip observations.

        Description:
            Fits a weighted quadratic curve ``x(y)`` (or linear curve when fewer
            than ``MIN_POINTS_FOR_QUADRATIC`` strips matched) and evaluates
            ordered bottom-to-top centerline and left/right carpet boundaries.

        Args:
            observations (List[StripObservation]): Bottom-to-top strip matches.
            frame_width (int): Full frame width in pixels.

        Returns:
            Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
                ``(center_points, left_boundary, right_boundary)``.
        """
        ys = np.array([float(o.y_full) for o in observations], dtype=np.float64)
        xs = np.array([float(o.center_x) for o in observations], dtype=np.float64)
        base_ws = np.array([float(o.confidence) for o in observations], dtype=np.float64)
        # Proximity weighting: give bottom/near-field observations stronger fit authority
        n_obs = len(observations)
        prog = np.linspace(0.0, 1.0, num=n_obs, dtype=np.float64)
        ws = base_ws * (1.0 + settings.NEAR_STRIP_FIT_WEIGHT_BOOST * (1.0 - prog))
        half_ws = np.array([float(o.estimated_half_width) for o in observations], dtype=np.float64)

        degree = (
            settings.POLYFIT_DEGREE
            if len(observations) >= settings.MIN_POINTS_FOR_QUADRATIC
            else 1
        )
        # Center y around mean for numerical conditioning
        y_mean = float(np.mean(ys))
        y_shifted = ys - y_mean
        coeffs = np.polyfit(y_shifted, xs, deg=degree, w=ws)

        # One-step robust residual rejection to ignore isolated top-strip adjacent-lane pulls
        if len(observations) >= settings.MIN_POINTS_FOR_QUADRATIC + 1:
            residuals = np.abs(xs - np.polyval(coeffs, y_shifted))
            max_res = float(frame_width) * settings.FIT_OUTLIER_RESIDUAL_RATIO
            inliers = residuals <= max_res
            if int(np.count_nonzero(inliers)) >= settings.MIN_POINTS_FOR_QUADRATIC:
                y_mean = float(np.mean(ys[inliers]))
                y_shifted = ys[inliers] - y_mean
                coeffs = np.polyfit(y_shifted, xs[inliers], deg=degree, w=ws[inliers])
                hw_coeffs = np.polyfit(y_shifted, half_ws[inliers], deg=1)
            else:
                hw_coeffs = np.polyfit(y_shifted, half_ws, deg=1)
        else:
            hw_coeffs = np.polyfit(y_shifted, half_ws, deg=1)

        sample_ys = np.linspace(float(ys[0]), float(ys[-1]), num=len(observations))
        center_pts: List[Tuple[int, int]] = []
        left_pts: List[Tuple[int, int]] = []
        right_pts: List[Tuple[int, int]] = []

        max_x = float(frame_width - 1)
        for y_val in sample_ys:
            dy = y_val - y_mean
            cx = float(np.clip(np.polyval(coeffs, dy), 0.0, max_x))
            hw = max(settings.MIN_RECONSTRUCTED_HALF_WIDTH_PX, float(np.polyval(hw_coeffs, dy)))
            lx = float(np.clip(cx - hw, 0.0, max_x))
            rx = float(np.clip(cx + hw, 0.0, max_x))
            y_int = int(round(y_val))
            center_pts.append((int(round(cx)), y_int))
            left_pts.append((int(round(lx)), y_int))
            right_pts.append((int(round(rx)), y_int))

        return (center_pts, left_pts, right_pts)

    @staticmethod
    def _blend_points(
        prev_pts: List[Tuple[int, int]],
        curr_pts: List[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        """Apply temporal exponential smoothing when point counts match.

        Description:
            Reduces frame-to-frame visual jitter in the yellow trajectory and
            drivable carpet while remaining responsive through quick turns.

        Args:
            prev_pts (List[Tuple[int, int]]): Previous frame polyline.
            curr_pts (List[Tuple[int, int]]): Current frame polyline.

        Returns:
            List[Tuple[int, int]]: Temporally smoothed polyline.
        """
        if not prev_pts or len(prev_pts) != len(curr_pts):
            return curr_pts
        alpha = settings.LANE_SMOOTHING_ALPHA
        blended: List[Tuple[int, int]] = []
        for (px, py), (cx, cy) in zip(prev_pts, curr_pts):
            bx = int(round((1.0 - alpha) * px + alpha * cx))
            by = int(round((1.0 - alpha) * py + alpha * cy))
            blended.append((bx, by))
        return blended

    def _build_turn_memory_fallback(self, frame_width: int) -> LaneTrackingResult:
        """Maintain decaying previous trajectory during momentary hairpin occlusion.

        Description:
            Prevents steering from snapping back to 50% straight if a sharp
            hairpin temporarily removes visible lane markings for up to
            ``MAX_BLIND_FRAMES_MEMORY`` frames.

        Args:
            frame_width (int): Full frame width in pixels.

        Returns:
            LaneTrackingResult: Turn-memory fallback result with decayed confidence.
        """
        self._blind_frames += 1
        if (
            self._last_center_points
            and self._blind_frames <= settings.MAX_BLIND_FRAMES_MEMORY
        ):
            decay = settings.TURN_MEMORY_DECAY ** self._blind_frames
            mid_x = float(frame_width) * 0.5
            decayed_center = [
                (int(round(mid_x + (x - mid_x) * decay)), y)
                for (x, y) in self._last_center_points
            ]
            return LaneTrackingResult(
                detected=False,
                using_turn_memory=True,
                confidence=float(settings.TURN_MEMORY_BASE_CONFIDENCE * decay),
                center_points=decayed_center,
                left_boundary=self._last_left_boundary,
                right_boundary=self._last_right_boundary,
                dashed_points=[],
                observations=[],
                near_border_proximity=0.0,
                last_known_lane_side=self._last_known_lane_side,
            )

        return LaneTrackingResult(
            detected=False,
            using_turn_memory=False,
            confidence=0.0,
            center_points=[],
            left_boundary=[],
            right_boundary=[],
            dashed_points=[],
            observations=[],
            near_border_proximity=1.0,
            last_known_lane_side=self._last_known_lane_side,
        )
