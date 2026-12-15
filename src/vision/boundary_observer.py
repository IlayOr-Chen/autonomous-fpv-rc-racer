"""Color-agnostic solid road boundary observer and opaque-wall visibility mask builder.

input: PreprocessOutput (binary marking mask, isolated road mask, ROI scaling metadata)
output: RoadBoundaryObservation containing solid wall telemetry and binary drivable_corridor_mask
"""

from dataclasses import replace
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import settings
from src.vision.models import PreprocessOutput, RoadBoundaryObservation


class RoadBoundaryObserver:
    """Detects continuous solid road borders, filters geometric/temporal outliers, and builds wall masks.

    input: none
    output: initialized RoadBoundaryObserver with optional temporal smoothing and phantom-jump gating
    """

    _WALL_DILATE_KERNEL: np.ndarray = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            settings.WALL_OCCLUSION_DILATE_KERNEL_SIZE,
            settings.WALL_OCCLUSION_DILATE_KERNEL_SIZE,
        ),
    )
    _WALL_GLARE_SEAL_KERNEL: np.ndarray = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            settings.BOUNDARY_GLARE_SEAL_KERNEL_SIZE,
            settings.BOUNDARY_GLARE_SEAL_KERNEL_SIZE,
        ),
    )
    _WALL_FRONTIER_KERNEL: np.ndarray = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            settings.WALL_VISIBILITY_FRONTIER_DILATE_PX,
            settings.WALL_VISIBILITY_FRONTIER_DILATE_PX,
        ),
    )

    def __init__(self) -> None:
        """Initialize temporal smoothing and single-frame phantom-border gate state.

        input: none
        output: None
        """
        self._smooth_left_x: Optional[float] = None
        self._smooth_right_x: Optional[float] = None
        self._smooth_slope: Optional[float] = None
        self._smooth_x_norm: Optional[float] = None
        self._left_pending_x: Optional[float] = None
        self._left_pending_count: int = 0
        self._right_pending_x: Optional[float] = None
        self._right_pending_count: int = 0

    def reset(self) -> None:
        """Clear temporal border smoothing and pending jump confirmation buffers.

        input: none
        output: None
        """
        self._smooth_left_x = None
        self._smooth_right_x = None
        self._smooth_slope = None
        self._smooth_x_norm = None
        self._left_pending_x = None
        self._left_pending_count = 0
        self._right_pending_x = None
        self._right_pending_count = 0

    def _gate_and_smooth_side(
        self,
        raw_val: Optional[float],
        prev_smooth: Optional[float],
        pending_val: Optional[float],
        pending_count: int,
    ) -> Tuple[Optional[float], Optional[float], Optional[float], int, bool]:
        """Reject single-frame phantom border jumps and EMA-smooth confirmed border positions.

        input: raw_val (Optional[float]), prev_smooth (Optional[float]), pending_val (Optional[float]), pending_count (int)
        output: tuple of (filtered_val, updated_smooth, updated_pending, updated_pending_count, was_rejected)
        """
        if raw_val is None:
            return (None, None, None, 0, False)
        if prev_smooth is None:
            return (raw_val, raw_val, None, 0, False)
        jump = abs(raw_val - prev_smooth)
        if jump > settings.BOUNDARY_MAX_SINGLE_FRAME_JUMP_NORM:
            if (
                pending_val is not None
                and abs(raw_val - pending_val) <= settings.BOUNDARY_MAX_SINGLE_FRAME_JUMP_NORM * 0.5
            ):
                new_count = pending_count + 1
            else:
                new_count = 1
            if new_count < settings.BOUNDARY_RELOCK_CONFIRM_FRAMES:
                return (prev_smooth, prev_smooth, raw_val, new_count, True)
            # Confirmed jump over consecutive frames -> accept new position cleanly
            return (raw_val, raw_val, None, 0, False)

        # Smooth tiny jitter (< micro_delta) while tracking fast real turn motion with zero phase lag
        alpha = (
            settings.BOUNDARY_TEMPORAL_EMA_ALPHA
            if jump < settings.BOUNDARY_SMOOTH_MICRO_DELTA_NORM
            else 1.0
        )
        smoothed = (1.0 - alpha) * prev_smooth + alpha * raw_val
        return (smoothed, smoothed, None, 0, False)

    def observe_tracked(
        self,
        pre: PreprocessOutput,
        frame_width: int,
        camera_center_offset_pct: float = settings.DEFAULT_CAMERA_CENTER_OFFSET_PCT,
    ) -> RoadBoundaryObservation:
        """Run stateless border observation followed by temporal EMA smoothing and phantom-jump gating.

        input: pre (PreprocessOutput), frame_width (int), camera_center_offset_pct (float)
        output: temporally stabilized RoadBoundaryObservation with smooth border coordinates
        """
        obs = self.observe(
            pre=pre,
            frame_width=frame_width,
            camera_center_offset_pct=camera_center_offset_pct,
        )
        if not obs.boundary_visible:
            self.reset()
            return obs

        filt_left, self._smooth_left_x, self._left_pending_x, self._left_pending_count, _ = (
            self._gate_and_smooth_side(
                obs.left_border_x_norm,
                self._smooth_left_x,
                self._left_pending_x,
                self._left_pending_count,
            )
        )
        filt_right, self._smooth_right_x, self._right_pending_x, self._right_pending_count, _ = (
            self._gate_and_smooth_side(
                obs.right_border_x_norm,
                self._smooth_right_x,
                self._right_pending_x,
                self._right_pending_count,
            )
        )

        if self._smooth_x_norm is None or self._smooth_slope is None:
            self._smooth_x_norm = obs.boundary_x_norm
            self._smooth_slope = obs.boundary_slope
        else:
            delta_x = abs(obs.boundary_x_norm - self._smooth_x_norm)
            delta_s = abs(obs.boundary_slope - self._smooth_slope)
            is_micro_jitter = (
                delta_x < settings.BOUNDARY_SMOOTH_MICRO_DELTA_NORM
                and delta_s < settings.BOUNDARY_SMOOTH_MICRO_DELTA_NORM
            )
            alpha = settings.BOUNDARY_TEMPORAL_EMA_ALPHA if is_micro_jitter else 1.0
            self._smooth_x_norm = (1.0 - alpha) * self._smooth_x_norm + alpha * obs.boundary_x_norm
            self._smooth_slope = (1.0 - alpha) * self._smooth_slope + alpha * obs.boundary_slope

        return replace(
            obs,
            boundary_x_norm=float(self._smooth_x_norm),
            boundary_slope=float(self._smooth_slope),
            left_border_x_norm=filt_left,
            right_border_x_norm=filt_right,
        )

    @classmethod
    def observe(
        cls,
        pre: PreprocessOutput,
        frame_width: int,
        camera_center_offset_pct: float = settings.DEFAULT_CAMERA_CENTER_OFFSET_PCT,
    ) -> RoadBoundaryObservation:
        """Detect solid road borders, cast bottom-up opaque-wall occlusion, and compute clearances.

        input: pre (PreprocessOutput), frame_width (int), camera_center_offset_pct (float)
        output: RoadBoundaryObservation with wall side, margin, front_wall_distance_norm, open_corridor_bias, and drivable_corridor_mask
        """
        marking_full = (
            pre.border_marking_mask
            if pre.border_marking_mask is not None
            else pre.marking_mask
        )
        road_full = pre.road_mask
        full_h, full_w = marking_full.shape[:2]
        if full_h <= 1 or full_w <= 1:
            return RoadBoundaryObservation()

        # Run coarse solid-wall segmentation & occlusion at canonical 320px scale for 4x speedup
        # while returning drivable_corridor_mask at exact full ROI resolution for 640px dash extraction
        stride = (
            settings.VISION_DEBUG_STRIDE
            if full_w > int(settings.VISION_REF_WIDTH_PX)
            else 1
        )
        if stride > 1:
            marking_mask = marking_full[::stride, ::stride]
            road_mask = road_full[::stride, ::stride]
            eff_scale_x = pre.scale_x * (float(full_w) / float(max(1, marking_mask.shape[1])))
            eff_scale_y = pre.scale_y * (float(full_h) / float(max(1, marking_mask.shape[0])))
        else:
            marking_mask = marking_full
            road_mask = road_full
            eff_scale_x = pre.scale_x
            eff_scale_y = pre.scale_y

        roi_h, roi_w = marking_mask.shape[:2]
        active_top_y = int(round(float(roi_h) * settings.FAR_FIELD_IGNORE_TOP_RATIO))
        active_h = max(1, roi_h - active_top_y)
        active_markings = marking_mask[active_top_y:roi_h, 0:roi_w]

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            active_markings,
            connectivity=settings.CONNECTED_COMPONENTS_CONNECTIVITY,
        )
        if num_labels <= 1:
            full_open_mask = np.full((full_h, full_w), settings.BINARY_MASK_MAX_VAL, dtype=np.uint8)
            return RoadBoundaryObservation(drivable_corridor_mask=full_open_mask)

        road_bool = road_mask > 0
        roi_area = float(max(1, roi_w * active_h))
        center_frac = 0.5 + (camera_center_offset_pct / settings.PERCENT_SCALE)
        cal_center_work = float(roi_w) * max(
            settings.CAMERA_CENTER_FRACTION_MIN,
            min(settings.CAMERA_CENTER_FRACTION_MAX, center_frac),
        )
        half_roi_w = max(1.0, float(roi_w) * 0.5)
        probe_px = max(
            settings.DASH_EDGE_MARGIN_PX,
            int(round(float(roi_w) * settings.BOUNDARY_FLANK_PROBE_RATIO)),
        )

        solid_wall_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        best_candidate: Optional[Tuple[float, str, float, float, float]] = None
        left_border_x_norm: Optional[float] = None
        right_border_x_norm: Optional[float] = None
        left_border_points: List[Tuple[int, int]] = []
        right_border_points: List[Tuple[int, int]] = []
        all_polylines: List[List[Tuple[int, int]]] = []
        # Store (p_near, p_far, angle_rad, side) for collinear broken-border bridging
        wall_segments: List[Tuple[Tuple[float, float], Tuple[float, float], float, str]] = []
        asymmetric_fragments: List[
            Tuple[
                int,
                int,
                int,
                int,
                np.ndarray,
                str,
                Tuple[float, float],
                Tuple[float, float],
                float,
                List[Tuple[float, float]],
            ]
        ] = []

        w_scale = max(1.0, float(roi_w) / settings.VISION_REF_WIDTH_PX)
        area_scale = w_scale * w_scale
        min_boundary_area = int(round(float(settings.BOUNDARY_MIN_AREA_PX) * area_scale))
        min_horiz_wall_area = int(round(float(settings.BOUNDARY_HORIZ_WALL_MIN_AREA_PX) * area_scale))

        for cid in range(1, num_labels):
            bx = int(stats[cid, cv2.CC_STAT_LEFT])
            by_rel = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])

            w_ratio = float(bw) / float(max(1, roi_w))
            h_ratio = float(bh) / float(max(1, active_h))
            area_ratio = float(area) / roi_area
            approx_perim_ratio = (2.0 * float(bw + bh)) / float(max(1, roi_w))

            is_thin_horiz_wall = (
                w_ratio >= settings.BOUNDARY_HORIZ_WALL_MIN_WIDTH_RATIO
                and float(bw) >= float(max(1, bh)) * settings.BOUNDARY_HORIZ_WALL_MIN_ASPECT
                and area >= min_horiz_wall_area
            )
            if area < min_boundary_area and not is_thin_horiz_wall:
                continue

            by = by_rel + active_top_y
            y0 = max(0, by)
            y1 = min(roi_h, by + bh)
            x1 = min(roi_w, bx + bw)
            if y1 <= y0 or x1 <= bx:
                continue

            # Compute road-flank asymmetry first so glare-broken outer border fragments can be identified
            lx0 = max(0, bx - probe_px)
            lx1 = max(0, bx)
            rx0 = min(roi_w, bx + bw)
            rx1 = min(roi_w, bx + bw + probe_px)
            band_h = max(1, y1 - y0)
            has_left_flank = lx1 > lx0
            has_right_flank = rx1 > rx0
            left_road = (
                float(np.count_nonzero(road_bool[y0:y1, lx0:lx1]))
                / float(band_h * (lx1 - lx0))
                if has_left_flank
                else 0.0
            )
            right_road = (
                float(np.count_nonzero(road_bool[y0:y1, rx0:rx1]))
                / float(band_h * (rx1 - rx0))
                if has_right_flank
                else 0.0
            )
            cx = float(centroids[cid, 0])
            # Only trust flank road asymmetry when BOTH left and right probe windows lie inside the frame;
            # a wall touching the right edge (rx1==rx0 -> right_road=0) must never falsely invert its side!
            flank_valid = has_left_flank and has_right_flank
            flank_asym = abs(right_road - left_road) if flank_valid else 0.0

            if flank_valid and (right_road - left_road) >= settings.BOUNDARY_FLANK_ASYMMETRY_MIN:
                side = settings.BOUNDARY_SIDE_LEFT
            elif flank_valid and (left_road - right_road) >= settings.BOUNDARY_FLANK_ASYMMETRY_MIN:
                side = settings.BOUNDARY_SIDE_RIGHT
            else:
                side = (
                    settings.BOUNDARY_SIDE_LEFT
                    if cx < cal_center_work
                    else settings.BOUNDARY_SIDE_RIGHT
                )

            # Select continuous solid-border components (never misclassify a tall foreground center dash
            # flanked symmetrically by road on both sides as an opaque outer border wall!)
            is_foreground_center_dash = (
                not is_thin_horiz_wall
                and w_ratio <= settings.BOUNDARY_CENTER_DASH_MAX_W_RATIO
                and h_ratio <= settings.BOUNDARY_CENTER_DASH_MAX_H_RATIO
                and area_ratio <= settings.DASH_MAX_AREA_RATIO
                and min(left_road, right_road) >= settings.BOUNDARY_CENTER_DASH_MIN_FLANK_ROAD
                and flank_asym < settings.BOUNDARY_FLANK_ASYMMETRY_MIN
            )
            is_solid = (not is_foreground_center_dash) and (
                is_thin_horiz_wall
                or w_ratio > settings.DASH_MAX_WIDTH_RATIO
                or h_ratio > settings.DASH_MAX_HEIGHT_RATIO
                or area_ratio > settings.DASH_MAX_AREA_RATIO
                or approx_perim_ratio > settings.DASH_MAX_PERIMETER_RATIO
            )
            is_off_center_glare_frag = (
                (not is_solid)
                and (
                    h_ratio >= settings.BOUNDARY_GLARE_FRAG_MIN_H_RATIO
                    or w_ratio >= settings.BOUNDARY_GLARE_FRAG_MIN_W_RATIO
                )
                and abs(cx - cal_center_work)
                >= float(roi_w) * settings.BOUNDARY_GLARE_FRAG_MIN_CENTER_OFFSET_RATIO
            )
            if (
                not is_solid
                and flank_asym < settings.DASH_FLANK_MAX_ASYMMETRY
                and not is_off_center_glare_frag
            ):
                continue

            comp_sub = labels[by_rel : by_rel + (y1 - y0), bx:x1] == cid
            work_pts = cls._sample_component_spine(comp_sub=comp_sub, bx=bx, by=by, roi_w=roi_w)
            if len(work_pts) < settings.MIN_POINTS_FOR_SLOPE:
                continue

            # Use closest (max y) and farthest (min y) spine points for margin/slope
            # while preserving strict monotonic spine order in work_pts for smooth guardrails
            near_x, near_y = max(work_pts, key=lambda pt: pt[1])
            far_x, far_y = min(work_pts, key=lambda pt: pt[1])
            dy_up = max(1.0, near_y - far_y)
            slope_rad = math.atan2(far_x - near_x, dy_up)

            # For wide sweeping diagonal corner borders OR weak flank asymmetry, resolve side strictly
            # from geometric slope so '/' ALWAYS opens RIGHT (LEFT wall) and '\' ALWAYS opens LEFT (RIGHT wall)
            # without EVER flipping on centroid drift or edge-clipped bounding boxes!
            is_sweeping_diagonal = (
                w_ratio >= settings.BOUNDARY_SWEEPING_WIDTH_MIN_RATIO
                and abs(slope_rad) >= settings.BOUNDARY_SLOPE_SIDE_MIN_RAD
            )
            if is_sweeping_diagonal or (
                flank_asym < settings.BOUNDARY_FLANK_ASYMMETRY_MIN
                and abs(slope_rad) >= settings.BOUNDARY_SLOPE_SIDE_MIN_RAD
            ):
                side = (
                    settings.BOUNDARY_SIDE_LEFT
                    if slope_rad > 0.0
                    else settings.BOUNDARY_SIDE_RIGHT
                )

            if not is_solid:
                asymmetric_fragments.append(
                    (
                        bx,
                        y0,
                        x1,
                        y1,
                        comp_sub,
                        side,
                        (near_x, near_y),
                        (far_x, far_y),
                        slope_rad,
                        work_pts,
                    )
                )
                continue

            # Strict geometric validation: reject tiny, jagged, unanchored, or wrong-way phantom strokes
            if not cls._is_valid_border_geometry(
                work_pts=work_pts,
                bw=bw,
                bh=bh,
                roi_w=roi_w,
                side=side,
                slope_rad=slope_rad,
                left_road=left_road,
                right_road=right_road,
                is_thin_horiz_wall=is_thin_horiz_wall,
                road_bool=road_bool,
                by=by,
                y1=y1,
                bx=bx,
                x1=x1,
            ):
                continue

            solid_wall_mask[y0:y1, bx:x1][comp_sub] = settings.BINARY_MASK_MAX_VAL
            wall_segments.append(((near_x, near_y), (far_x, far_y), slope_rad, side))

            max_x_f = float(frame_width - 1)
            roi_y_f = float(pre.roi_y_start)
            full_pts: List[Tuple[int, int]] = [
                (
                    int(round(max(0.0, min(max_x_f, px * eff_scale_x)))),
                    int(round(roi_y_f + py * eff_scale_y)),
                )
                for (px, py) in work_pts
            ]
            all_polylines.append(full_pts)

            x_norm = max(-1.0, min(1.0, (near_x - cal_center_work) / half_roi_w))

            # Reject impossible-side assignments (e.g. a border at x=-0.42 must never populate right_border_x_norm)
            if side == settings.BOUNDARY_SIDE_RIGHT and x_norm < -settings.BOUNDARY_WRONG_SIDE_MAX_NORM:
                if slope_rad >= 0.0:
                    side = settings.BOUNDARY_SIDE_LEFT
            elif side == settings.BOUNDARY_SIDE_LEFT and x_norm > settings.BOUNDARY_WRONG_SIDE_MAX_NORM:
                if slope_rad <= 0.0:
                    side = settings.BOUNDARY_SIDE_RIGHT

            if side == settings.BOUNDARY_SIDE_LEFT:
                margin = max(0.0, min(1.0, -x_norm))
                # Prefer genuine left-side borders (x_norm <= wrong-side tolerance) closest to center
                if x_norm <= settings.BOUNDARY_WRONG_SIDE_MAX_NORM and (
                    left_border_x_norm is None
                    or (x_norm <= 0.0 and (left_border_x_norm > 0.0 or x_norm > left_border_x_norm))
                ):
                    left_border_x_norm = x_norm
                    left_border_points = full_pts
            elif side == settings.BOUNDARY_SIDE_RIGHT:
                margin = max(0.0, min(1.0, x_norm))
                # Prefer genuine right-side borders (x_norm >= -wrong-side tolerance) closest to center
                if x_norm >= -settings.BOUNDARY_WRONG_SIDE_MAX_NORM and (
                    right_border_x_norm is None
                    or (x_norm >= 0.0 and (right_border_x_norm < 0.0 or x_norm < right_border_x_norm))
                ):
                    right_border_x_norm = x_norm
                    right_border_points = full_pts
            else:
                margin = max(0.0, min(1.0, abs(x_norm)))

            if best_candidate is None or margin < best_candidate[0]:
                best_candidate = (margin, side, x_norm, slope_rad, float(area))

        # Bridge small glare gaps between collinear solid borders and edge/glare fragments
        if wall_segments or len(asymmetric_fragments) >= settings.MIN_POINTS_FOR_SLOPE:
            bridged_indices = cls._bridge_collinear_wall_gaps(
                solid_wall_mask=solid_wall_mask,
                wall_segments=wall_segments,
                asymmetric_fragments=asymmetric_fragments,
                roi_w=roi_w,
            )
            for f_idx in bridged_indices:
                _, _, _, _, _, f_side, f_near, _, f_slope, f_work_pts = asymmetric_fragments[f_idx]
                max_x_f = float(frame_width - 1)
                roi_y_f = float(pre.roi_y_start)
                f_full_pts: List[Tuple[int, int]] = [
                    (
                        int(round(max(0.0, min(max_x_f, px * eff_scale_x)))),
                        int(round(roi_y_f + py * eff_scale_y)),
                    )
                    for (px, py) in f_work_pts
                ]
                all_polylines.append(f_full_pts)
                f_x_norm = max(-1.0, min(1.0, (f_near[0] - cal_center_work) / half_roi_w))
                if f_side == settings.BOUNDARY_SIDE_RIGHT and f_x_norm < -settings.BOUNDARY_WRONG_SIDE_MAX_NORM:
                    if f_slope >= 0.0:
                        f_side = settings.BOUNDARY_SIDE_LEFT
                elif f_side == settings.BOUNDARY_SIDE_LEFT and f_x_norm > settings.BOUNDARY_WRONG_SIDE_MAX_NORM:
                    if f_slope <= 0.0:
                        f_side = settings.BOUNDARY_SIDE_RIGHT
                if f_side == settings.BOUNDARY_SIDE_LEFT:
                    f_margin = max(0.0, min(1.0, -f_x_norm))
                    if f_x_norm <= settings.BOUNDARY_WRONG_SIDE_MAX_NORM and (
                        left_border_x_norm is None or f_x_norm > left_border_x_norm
                    ):
                        left_border_x_norm = f_x_norm
                        left_border_points = f_full_pts
                elif f_side == settings.BOUNDARY_SIDE_RIGHT:
                    f_margin = max(0.0, min(1.0, f_x_norm))
                    if f_x_norm >= -settings.BOUNDARY_WRONG_SIDE_MAX_NORM and (
                        right_border_x_norm is None or f_x_norm < right_border_x_norm
                    ):
                        right_border_x_norm = f_x_norm
                        right_border_points = f_full_pts
                else:
                    f_margin = max(0.0, min(1.0, abs(f_x_norm)))
                if best_candidate is None or f_margin < best_candidate[0]:
                    best_candidate = (
                        f_margin,
                        f_side,
                        f_x_norm,
                        f_slope,
                        float(settings.BOUNDARY_MIN_AREA_PX),
                    )

        if best_candidate is None:
            full_open_mask = np.full((full_h, full_w), settings.BINARY_MASK_MAX_VAL, dtype=np.uint8)
            return RoadBoundaryObservation(drivable_corridor_mask=full_open_mask)

        # Glare-seal morphological closing along validated solid borders seals specular marker gaps
        sealed_wall_mask = cv2.morphologyEx(
            solid_wall_mask,
            cv2.MORPH_CLOSE,
            cls._WALL_GLARE_SEAL_KERNEL,
        )

        # Build opaque-wall drivable corridor mask (upward ray-cast intersected with bumper flood-fill)
        drivable_mask, front_wall_dist, open_bias = cls._build_wall_occlusion_mask(
            solid_wall_mask=sealed_wall_mask,
            cal_center_work=cal_center_work,
        )
        # Filter out secondary behind-wall polylines (e.g. off-road warning signs beyond the solid road border)
        frontier_bool = cv2.dilate(drivable_mask, cls._WALL_FRONTIER_KERNEL) > 0
        visible_polylines: List[List[Tuple[int, int]]] = []
        for poly in all_polylines:
            touches_frontier = False
            for fx, fy in poly:
                wx = int(round(float(fx) / max(settings.EPSILON_SAFE_DIV, eff_scale_x)))
                wy = int(round(float(fy - pre.roi_y_start) / max(settings.EPSILON_SAFE_DIV, eff_scale_y)))
                if 0 <= wy < roi_h and 0 <= wx < roi_w and frontier_bool[wy, wx]:
                    touches_frontier = True
                    break
            if touches_frontier:
                visible_polylines.append(poly)
        if visible_polylines:
            all_polylines = visible_polylines

        if drivable_mask.shape[:2] != (full_h, full_w):
            drivable_mask = cv2.resize(
                drivable_mask,
                (full_w, full_h),
                interpolation=cv2.INTER_NEAREST,
            )

        # Non-crossing sanity check: left border must stay strictly left of right border
        if (
            left_border_x_norm is not None
            and right_border_x_norm is not None
            and left_border_x_norm >= (right_border_x_norm - settings.BOUNDARY_MIN_SEPARATION_NORM)
        ):
            if abs(left_border_x_norm) <= abs(right_border_x_norm):
                right_border_x_norm = None
                right_border_points = []
            else:
                left_border_x_norm = None
                left_border_points = []

        margin, side, x_norm, slope_rad, _ = best_candidate

        # Pixel-verified open-corridor reconciliation: when only a single sweeping outer corner wall
        # is visible and the drivable road mask unambiguously shows open road on one side (open_bias),
        # ensure side NEVER contradicts the open corridor — while protecting sweeping diagonal walls
        # whose slope geometrically defines their side ('/' positive slope = LEFT wall curving right;
        # '\' negative slope = RIGHT wall curving left)!
        single_wall_only = (left_border_x_norm is None) != (right_border_x_norm is None)
        if single_wall_only:
            if (
                side == settings.BOUNDARY_SIDE_RIGHT
                and slope_rad >= settings.BOUNDARY_SWEEP_SLOPE_PROTECT_RAD
            ):
                side = settings.BOUNDARY_SIDE_LEFT
                if right_border_x_norm is not None:
                    left_border_x_norm = min(0.0, right_border_x_norm)
                    left_border_points = right_border_points
                    right_border_x_norm = None
                    right_border_points = []
            elif (
                side == settings.BOUNDARY_SIDE_LEFT
                and slope_rad <= -settings.BOUNDARY_SWEEP_SLOPE_PROTECT_RAD
            ):
                side = settings.BOUNDARY_SIDE_RIGHT
                if left_border_x_norm is not None:
                    right_border_x_norm = max(0.0, left_border_x_norm)
                    right_border_points = left_border_points
                    left_border_x_norm = None
                    left_border_points = []
            elif abs(open_bias) >= settings.BOUNDARY_OPEN_BIAS_RECONCILE_MIN:
                if (
                    open_bias > 0.0
                    and side == settings.BOUNDARY_SIDE_RIGHT
                    and slope_rad > -settings.BOUNDARY_SWEEP_SLOPE_PROTECT_RAD
                ):
                    side = settings.BOUNDARY_SIDE_LEFT
                    if right_border_x_norm is not None:
                        left_border_x_norm = min(0.0, right_border_x_norm)
                        left_border_points = right_border_points
                        right_border_x_norm = None
                        right_border_points = []
                elif (
                    open_bias < 0.0
                    and side == settings.BOUNDARY_SIDE_LEFT
                    and slope_rad < settings.BOUNDARY_SWEEP_SLOPE_PROTECT_RAD
                ):
                    side = settings.BOUNDARY_SIDE_RIGHT
                    if left_border_x_norm is not None:
                        right_border_x_norm = max(0.0, left_border_x_norm)
                        right_border_points = left_border_points
                        left_border_x_norm = None
                        left_border_points = []

        return RoadBoundaryObservation(
            boundary_visible=True,
            boundary_side=side,
            boundary_x_norm=x_norm,
            boundary_slope=slope_rad,
            boundary_margin=margin,
            guardrail_polylines=all_polylines,
            drivable_corridor_mask=drivable_mask,
            front_wall_distance_norm=front_wall_dist,
            open_corridor_bias=open_bias,
            left_border_x_norm=left_border_x_norm,
            right_border_x_norm=right_border_x_norm,
            left_border_points=left_border_points,
            right_border_points=right_border_points,
        )

    @staticmethod
    def _bridge_collinear_wall_gaps(
        solid_wall_mask: np.ndarray,
        wall_segments: List[Tuple[Tuple[float, float], Tuple[float, float], float, str]],
        asymmetric_fragments: List[
            Tuple[
                int,
                int,
                int,
                int,
                np.ndarray,
                str,
                Tuple[float, float],
                Tuple[float, float],
                float,
                List[Tuple[float, float]],
            ]
        ],
        roi_w: int,
    ) -> List[int]:
        """Bridge small glare gaps between collinear solid borders and edge/glare fragments.

        input: solid_wall_mask (np.ndarray uint8), wall_segments (list), asymmetric_fragments (list), roi_w (int)
        output: sorted list of asymmetric_fragments indices that were collinearly bridged into solid_wall_mask
        """
        max_gap_px = max(
            float(settings.BOUNDARY_GAP_BRIDGE_KERNEL_SIZE),
            float(roi_w) * settings.BOUNDARY_COLLINEAR_MAX_GAP_RATIO,
        )
        max_angle_rad = math.radians(settings.BOUNDARY_COLLINEAR_MAX_ANGLE_DIFF_DEG)
        all_segs: List[Tuple[Tuple[float, float], Tuple[float, float], float, str, int]] = [
            (p0, p1, ang, sd, -1) for (p0, p1, ang, sd) in wall_segments
        ]
        for frag_idx, frag in enumerate(asymmetric_fragments):
            _, _, _, _, _, f_side, f_near, f_far, f_ang, _ = frag
            all_segs.append((f_near, f_far, f_ang, f_side, frag_idx))

        bridged_frags: set[int] = set()
        n_segs = len(all_segs)
        for i in range(n_segs):
            p0_a, p1_a, ang_a, side_a, frag_a = all_segs[i]
            for j in range(i + 1, n_segs):
                p0_b, p1_b, ang_b, side_b, frag_b = all_segs[j]
                if side_a != side_b:
                    continue
                if abs(ang_a - ang_b) > max_angle_rad:
                    continue
                # Find closest endpoint pair between segment A and segment B
                best_pair: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
                best_dist = max_gap_px + 1.0
                for ep_a in (p0_a, p1_a):
                    for ep_b in (p0_b, p1_b):
                        dist = math.hypot(ep_b[0] - ep_a[0], ep_b[1] - ep_a[1])
                        if dist <= max_gap_px and dist < best_dist:
                            best_dist = dist
                            best_pair = (ep_a, ep_b)
                if best_pair is None:
                    continue
                ep_a, ep_b = best_pair
                # Verify connector vector aligns with the segments' shared direction
                conn_dx = ep_b[0] - ep_a[0]
                conn_dy = ep_a[1] - ep_b[1]
                if conn_dy < 0.0:
                    conn_dx = -conn_dx
                    conn_dy = -conn_dy
                conn_ang = math.atan2(conn_dx, max(1.0, conn_dy))
                avg_ang = 0.5 * (ang_a + ang_b)
                if abs(conn_ang - avg_ang) > max_angle_rad:
                    continue

                # Absorb bridged asymmetric fragments and draw connector stroke into solid_wall_mask
                for f_idx in (frag_a, frag_b):
                    if f_idx >= 0:
                        fbx, fy0, fx1, fy1, fsub, _, _, _, _, _ = asymmetric_fragments[f_idx]
                        solid_wall_mask[fy0:fy1, fbx:fx1][fsub] = settings.BINARY_MASK_MAX_VAL
                        bridged_frags.add(f_idx)
                w_scale = max(1, int(round(float(roi_w) / settings.VISION_REF_WIDTH_PX)))
                cv2.line(
                    solid_wall_mask,
                    (int(round(ep_a[0])), int(round(ep_a[1]))),
                    (int(round(ep_b[0])), int(round(ep_b[1]))),
                    settings.BINARY_MASK_MAX_VAL,
                    settings.BOUNDARY_COLLINEAR_LINK_THICKNESS_PX * w_scale,
                )
        return sorted(bridged_frags)

    @classmethod
    def _build_wall_occlusion_mask(
        cls,
        solid_wall_mask: np.ndarray,
        cal_center_work: float,
    ) -> Tuple[np.ndarray, float, float]:
        """Build binary drivable_corridor_mask blocking all pixels beyond/behind any solid border.

        input: solid_wall_mask (np.ndarray uint8 ROI mask of solid borders), cal_center_work (float)
        output: tuple of (drivable_corridor_mask, front_wall_distance_norm, open_corridor_bias)
        """
        roi_h, roi_w = solid_wall_mask.shape[:2]
        dilated_wall = cv2.dilate(solid_wall_mask, cls._WALL_DILATE_KERNEL)
        wall_bool = dilated_wall > 0

        # 1. Pure vectorized boolean bottom-up ray-cast: stops immediately at the first solid wall pixel
        blocked_from_bottom = np.maximum.accumulate(wall_bool[::-1, :], axis=0)[::-1, :]
        ray_visible = ~blocked_from_bottom

        # 2. Bumper-anchored flood-fill connectivity at half scale for 3x faster 640px occlusion mask
        small_w = max(
            settings.ROAD_MASK_MIN_DOWNSCALE_W,
            min(int(settings.VISION_REF_WIDTH_PX), roi_w),
        )
        if small_w < roi_w:
            small_h = max(
                settings.ROAD_MASK_MIN_DOWNSCALE_H,
                int(round(float(roi_h) * float(small_w) / float(max(1, roi_w)))),
            )
            free_u8 = cv2.resize(
                (~wall_bool).astype(np.uint8) * settings.BINARY_MASK_MAX_VAL,
                (small_w, small_h),
                interpolation=cv2.INTER_NEAREST,
            )
            scale_c = float(small_w) / float(max(1, roi_w))
            num_cc, cc_labels = cv2.connectedComponents(
                free_u8, connectivity=settings.WALL_FLOOD_CONNECTIVITY
            )
            anchor_y0 = max(0, small_h - max(2, int(round(float(small_h) * settings.WALL_BUMPER_ANCHOR_Y_RATIO))))
            anchor_half_w = max(2, int(round(float(small_w) * settings.WALL_BUMPER_ANCHOR_X_HALF_RATIO)))
            ax0 = max(0, int(round(cal_center_work * scale_c)) - anchor_half_w)
            ax1 = min(small_w, int(round(cal_center_work * scale_c)) + anchor_half_w)
            anchor_patch = cc_labels[anchor_y0:small_h, ax0:ax1]
            nonzero_labels = anchor_patch[anchor_patch > 0]
            if num_cc > 1 and nonzero_labels.size > 0:
                bumper_cid = int(np.argmax(np.bincount(nonzero_labels)))
                bumper_small = (cc_labels == bumper_cid).astype(np.uint8) * settings.BINARY_MASK_MAX_VAL
                bumper_full = cv2.resize(bumper_small, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST) > 0
                visible_bool = ray_visible & bumper_full
            else:
                visible_bool = ray_visible
        else:
            free_u8 = (~wall_bool).astype(np.uint8) * settings.BINARY_MASK_MAX_VAL
            num_cc, cc_labels = cv2.connectedComponents(
                free_u8, connectivity=settings.WALL_FLOOD_CONNECTIVITY
            )
            anchor_y0 = max(0, roi_h - max(2, int(round(float(roi_h) * settings.WALL_BUMPER_ANCHOR_Y_RATIO))))
            anchor_half_w = max(2, int(round(float(roi_w) * settings.WALL_BUMPER_ANCHOR_X_HALF_RATIO)))
            ax0 = max(0, int(round(cal_center_work)) - anchor_half_w)
            ax1 = min(roi_w, int(round(cal_center_work)) + anchor_half_w)
            anchor_patch = cc_labels[anchor_y0:roi_h, ax0:ax1]
            nonzero_labels = anchor_patch[anchor_patch > 0]
            if num_cc > 1 and nonzero_labels.size > 0:
                bumper_cid = int(np.argmax(np.bincount(nonzero_labels)))
                visible_bool = ray_visible & (cc_labels == bumper_cid)
            else:
                visible_bool = ray_visible

        drivable_mask = visible_bool.astype(np.uint8) * settings.BINARY_MASK_MAX_VAL

        # 3. Front-wall distance inside central forward cone [35%, 65%] of ROI width
        cx0 = max(0, int(round(float(roi_w) * settings.FRONT_WALL_CONE_X_MIN_RATIO)))
        cx1 = min(roi_w, max(cx0 + 1, int(round(float(roi_w) * settings.FRONT_WALL_CONE_X_MAX_RATIO))))
        clear_rows_per_col = np.sum(ray_visible[:, cx0:cx1], axis=0, dtype=np.int32)
        sorted_clear = np.sort(clear_rows_per_col)
        pct_idx = int(
            round(
                (settings.FRONT_WALL_DIST_PERCENTILE / settings.PERCENT_SCALE)
                * float(max(0, sorted_clear.size - 1))
            )
        )
        front_wall_dist = float(
            np.clip(
                float(sorted_clear[pct_idx]) / float(max(1, roi_h)),
                0.0,
                1.0,
            )
        )

        # 4. Signed open-corridor bias (<0 more open space on left, >0 more open space on right)
        mid_col = max(1, min(roi_w - 1, int(round(cal_center_work))))
        left_area = float(np.count_nonzero(visible_bool[:, :mid_col]))
        right_area = float(np.count_nonzero(visible_bool[:, mid_col:]))
        open_bias = (right_area - left_area) / max(1.0, left_area + right_area)

        return (drivable_mask, front_wall_dist, float(np.clip(open_bias, -1.0, 1.0)))

    @staticmethod
    def _sample_component_spine(
        comp_sub: np.ndarray,
        bx: int,
        by: int,
        roi_w: int = int(settings.VISION_REF_WIDTH_PX),
    ) -> List[Tuple[float, float]]:
        """Sample an ordered bottom-to-top centerline spine along one solid border component.

        input: comp_sub (np.ndarray boolean bounding mask), bx (int left offset), by (int top offset), roi_w (int working ROI width)
        output: bottom-to-top list of (x_work, y_work) spine coordinates
        """
        bh, bw = comp_sub.shape[:2]
        if bh <= 0 or bw <= 0:
            return []

        # Use row-by-row x(y) tracing for vertical AND C-shaped curved hairpin arcs (single-valued in y)
        if float(bh) >= float(bw) * settings.BOUNDARY_VERT_TRACE_ASPECT_RATIO:
            n_samples = min(bh, settings.BOUNDARY_MAX_GUARDRAIL_POINTS)
            rows = np.linspace(bh - 1, 0, n_samples, dtype=np.int32)
            sampled = comp_sub[rows]
            counts = sampled.sum(axis=1)
            max_row_w = max(
                settings.DASH_EDGE_MARGIN_PX * 2,
                int(round(float(roi_w) * settings.BOUNDARY_SPINE_MAX_ROW_WIDTH_RATIO)),
            )
            narrow_valid = (counts > 0) & (counts <= max_row_w)
            valid = narrow_valid if np.count_nonzero(narrow_valid) >= settings.MIN_POINTS_FOR_SLOPE else (counts > 0)
            if not np.any(valid):
                return []
            x_coords = np.arange(bw, dtype=np.float32)
            mean_xs = (sampled[valid].astype(np.float32) @ x_coords) / counts[valid]
            valid_rows = rows[valid]
            pts_v: List[Tuple[float, float]] = []
            max_step_dx = settings.BOUNDARY_TRACE_MAX_ROW_DX_PX
            for mx, r in zip(mean_xs.tolist(), valid_rows.tolist()):
                px = float(bx) + float(mx)
                py = float(by + int(r))
                if not pts_v or abs(px - pts_v[-1][0]) <= max_step_dx:
                    pts_v.append((px, py))
            if len(pts_v) < settings.MIN_POINTS_FOR_SLOPE:
                pts_v = [
                    (float(bx) + float(mx), float(by + int(r)))
                    for mx, r in zip(mean_xs.tolist(), valid_rows.tolist())
                ]
            return RoadBoundaryObserver._smooth_spine(pts_v)

        n_samples = min(bw, settings.BOUNDARY_MAX_GUARDRAIL_POINTS)
        cols = np.linspace(0, bw - 1, n_samples, dtype=np.int32)
        sampled_cols = comp_sub[:, cols]
        counts_c = sampled_cols.sum(axis=0)
        valid_c = counts_c > 0
        if not np.any(valid_c):
            return []
        y_coords = np.arange(bh, dtype=np.float32)
        mean_ys = (y_coords @ sampled_cols[:, valid_c].astype(np.float32)) / counts_c[valid_c]
        valid_cols = cols[valid_c]
        pts_h: List[Tuple[float, float]] = []
        max_step_dy = settings.BOUNDARY_TRACE_MAX_COL_DY_PX
        for c, my in zip(valid_cols.tolist(), mean_ys.tolist()):
            px = float(bx + int(c))
            py = float(by) + float(my)
            if not pts_h or abs(py - pts_h[-1][1]) <= max_step_dy:
                pts_h.append((px, py))
        if len(pts_h) < settings.MIN_POINTS_FOR_SLOPE:
            pts_h = [
                (float(bx + int(c)), float(by) + float(my))
                for c, my in zip(valid_cols.tolist(), mean_ys.tolist())
            ]
        # Preserve strict monotonic x-order (never sort by noisy y!) and orient closer end first
        if len(pts_h) >= 2 and pts_h[-1][1] > pts_h[0][1]:
            pts_h.reverse()
        return RoadBoundaryObserver._smooth_spine(pts_h)

    @staticmethod
    def _smooth_spine(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Apply lightweight 3-point moving average to remove pixel-quantization kinks while preserving endpoints.

        input: pts (List[Tuple[float, float]]) ordered spine points
        output: smoothed ordered spine points
        """
        if len(pts) < settings.BOUNDARY_SPINE_MIN_SMOOTH_PTS:
            return pts
        wc = settings.BOUNDARY_SPINE_SMOOTH_WEIGHT_CENTER
        ws = settings.BOUNDARY_SPINE_SMOOTH_WEIGHT_SIDE
        out: List[Tuple[float, float]] = [pts[0]]
        for idx in range(1, len(pts) - 1):
            px = ws * pts[idx - 1][0] + wc * pts[idx][0] + ws * pts[idx + 1][0]
            py = ws * pts[idx - 1][1] + wc * pts[idx][1] + ws * pts[idx + 1][1]
            out.append((px, py))
        out.append(pts[-1])
        return out

    @staticmethod
    def _is_valid_border_geometry(
        work_pts: List[Tuple[float, float]],
        bw: int,
        bh: int,
        roi_w: int,
        side: str,
        slope_rad: float,
        left_road: float,
        right_road: float,
        is_thin_horiz_wall: bool,
        road_bool: np.ndarray,
        by: int,
        y1: int,
        bx: int,
        x1: int,
    ) -> bool:
        """Validate minimum stroke length, linearity smoothness, road adjacency, and plausible perspective slope.

        input: work_pts (list), bw (int), bh (int), roi_w (int), side (str), slope_rad (float), left_road (float), right_road (float), is_thin_horiz_wall (bool), road_bool (np.ndarray), by (int), y1 (int), bx (int), x1 (int)
        output: True when the border candidate passes all geometric and road-contact checks
        """
        near_x, near_y = work_pts[0]
        far_x, far_y = work_pts[-1]
        chord_len = math.hypot(far_x - near_x, far_y - near_y)
        min_len = float(roi_w) * settings.BOUNDARY_MIN_STROKE_LENGTH_RATIO
        if chord_len < min_len and not is_thin_horiz_wall:
            return False

        # 2nd-order curved polynomial smoothness check: tracks 90/180-deg hairpin arcs cleanly,
        # while strictly rejecting erratic high-residual zigzag noise blobs.
        # Fast O(N) straight-chord upper bound skips np.polyfit whenever the stroke is already straight.
        if len(work_pts) >= settings.BOUNDARY_QUAD_MIN_POINTS and chord_len > settings.EPSILON_SAFE_DIV:
            allowed_resid = max(
                settings.BOUNDARY_QUAD_MAX_RESIDUAL_MIN_PX,
                chord_len * settings.BOUNDARY_QUAD_MAX_RESIDUAL_RATIO,
            )
            vx = far_x - near_x
            vy = far_y - near_y
            inv_chord = 1.0 / chord_len
            max_chord_resid = max(
                abs((px - near_x) * vy - (py - near_y) * vx) * inv_chord
                for (px, py) in work_pts
            )
            if max_chord_resid > allowed_resid:
                xs_arr = np.array([pt[0] for pt in work_pts], dtype=np.float32)
                ys_arr = np.array([pt[1] for pt in work_pts], dtype=np.float32)
                y_span = float(np.max(ys_arr) - np.min(ys_arr))
                x_span = float(np.max(xs_arr) - np.min(xs_arr))
                if y_span >= x_span and y_span > settings.EPSILON_SAFE_DIV:
                    coeffs = np.polyfit(ys_arr, xs_arr, settings.BOUNDARY_QUAD_POLY_DEGREE)
                    fitted = np.polyval(coeffs, ys_arr)
                    max_quad_resid = float(np.max(np.abs(xs_arr - fitted)))
                elif x_span > settings.EPSILON_SAFE_DIV:
                    coeffs = np.polyfit(xs_arr, ys_arr, settings.BOUNDARY_QUAD_POLY_DEGREE)
                    fitted = np.polyval(coeffs, xs_arr)
                    max_quad_resid = float(np.max(np.abs(ys_arr - fitted)))
                else:
                    max_quad_resid = 0.0
                if max_quad_resid > allowed_resid:
                    return False

            # Count sharp back-and-forth lateral reversals along the spine (zigzag phantom detector)
            reversals = 0
            prev_step_sign = 0
            min_step = settings.BOUNDARY_ZIGZAG_MIN_STEP_PX
            for idx in range(len(work_pts) - 1):
                step_dx = work_pts[idx + 1][0] - work_pts[idx][0]
                if abs(step_dx) < min_step:
                    continue
                cur_sign = 1 if step_dx > 0.0 else -1
                if prev_step_sign != 0 and cur_sign != prev_step_sign:
                    reversals += 1
                    if reversals > settings.BOUNDARY_ZIGZAG_MAX_REVERSALS:
                        return False
                prev_step_sign = cur_sign

        # Inner road-surface adjacency check (or below/enclosed road adjacency for curved front-corner walls)
        is_horiz_like = is_thin_horiz_wall or (float(bw) >= float(max(1, bh)) * settings.BOUNDARY_HORIZ_ASPECT_EXEMPT)
        if is_horiz_like:
            below_y1 = min(
                road_bool.shape[0],
                y1 + max(settings.BOUNDARY_BELOW_PROBE_MIN_PX, settings.DASH_EDGE_MARGIN_PX * 2),
            )
            below_road = (
                float(np.count_nonzero(road_bool[y1:below_y1, bx:x1]))
                / float(max(1, (below_y1 - y1) * max(1, x1 - bx)))
                if below_y1 > y1
                else max(left_road, right_road)
            )
            box_road = float(np.count_nonzero(road_bool[by:y1, bx:x1])) / float(
                max(1, (y1 - by) * max(1, x1 - bx))
            )
            if (
                max(below_road, left_road, right_road) < settings.BOUNDARY_MIN_INNER_ROAD_RATIO
                and box_road < settings.BOUNDARY_HORIZ_BOX_ROAD_MIN_RATIO
            ):
                return False
            return True

        inner_road = right_road if side == settings.BOUNDARY_SIDE_LEFT else left_road
        if max(inner_road, left_road, right_road) < settings.BOUNDARY_MIN_INNER_ROAD_RATIO:
            return False

        # Plausible perspective side orientation (non-horizontal left borders lean right going up, right lean left)
        if side == settings.BOUNDARY_SIDE_LEFT and slope_rad < -settings.BOUNDARY_MAX_WRONG_SIDE_SLOPE_RAD:
            return False
        if side == settings.BOUNDARY_SIDE_RIGHT and slope_rad > settings.BOUNDARY_MAX_WRONG_SIDE_SLOPE_RAD:
            return False
        return True
