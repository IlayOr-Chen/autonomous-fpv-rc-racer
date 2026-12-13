"""Color-agnostic solid road boundary observer and opaque-wall visibility mask builder.

input: PreprocessOutput (binary marking mask, isolated road mask, ROI scaling metadata)
output: RoadBoundaryObservation containing solid wall telemetry and binary drivable_corridor_mask
"""

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import settings
from src.vision.models import PreprocessOutput, RoadBoundaryObservation


class RoadBoundaryObserver:
    """Detects continuous solid road borders and builds an opaque-wall occlusion mask.

    input: none
    output: initialized stateless RoadBoundaryObserver
    """

    _WALL_DILATE_KERNEL: np.ndarray = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            settings.WALL_OCCLUSION_DILATE_KERNEL_SIZE,
            settings.WALL_OCCLUSION_DILATE_KERNEL_SIZE,
        ),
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

        full_open_mask = np.full((full_h, full_w), settings.BINARY_MASK_MAX_VAL, dtype=np.uint8)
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
            return RoadBoundaryObservation(drivable_corridor_mask=full_open_mask)

        road_bool = road_mask > 0
        roi_area = float(max(1, roi_w * active_h))
        center_frac = 0.5 + (camera_center_offset_pct / settings.PERCENT_SCALE)
        cal_center_work = float(roi_w) * float(
            np.clip(
                center_frac,
                settings.CAMERA_CENTER_FRACTION_MIN,
                settings.CAMERA_CENTER_FRACTION_MAX,
            )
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
        asymmetric_fragments: List[Tuple[int, int, int, int, np.ndarray, str, Tuple[float, float], Tuple[float, float], float]] = []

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
            left_road = (
                float(np.count_nonzero(road_bool[y0:y1, lx0:lx1]))
                / float(band_h * (lx1 - lx0))
                if lx1 > lx0
                else 0.0
            )
            right_road = (
                float(np.count_nonzero(road_bool[y0:y1, rx0:rx1]))
                / float(band_h * (rx1 - rx0))
                if rx1 > rx0
                else 0.0
            )
            cx = float(centroids[cid, 0])
            flank_asym = abs(right_road - left_road)

            if (right_road - left_road) >= settings.BOUNDARY_FLANK_ASYMMETRY_MIN:
                side = settings.BOUNDARY_SIDE_LEFT
            elif (left_road - right_road) >= settings.BOUNDARY_FLANK_ASYMMETRY_MIN:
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
            comp_sub = labels[by_rel : by_rel + (y1 - y0), bx:x1] == cid
            work_pts = cls._sample_component_spine(comp_sub=comp_sub, bx=bx, by=by)
            if len(work_pts) < settings.MIN_POINTS_FOR_SLOPE:
                continue

            near_x, near_y = work_pts[0]
            far_x, far_y = work_pts[-1]
            dy_up = max(1.0, near_y - far_y)
            slope_rad = math.atan2(far_x - near_x, dy_up)

            if not is_solid:
                if flank_asym >= settings.DASH_FLANK_MAX_ASYMMETRY:
                    asymmetric_fragments.append(
                        (bx, y0, x1, y1, comp_sub, side, (near_x, near_y), (far_x, far_y), slope_rad)
                    )
                continue

            solid_wall_mask[y0:y1, bx:x1][comp_sub] = settings.BINARY_MASK_MAX_VAL
            wall_segments.append(((near_x, near_y), (far_x, far_y), slope_rad, side))

            full_pts: List[Tuple[int, int]] = [
                (
                    int(round(float(np.clip(px * eff_scale_x, 0.0, float(frame_width - 1))))),
                    int(round(float(pre.roi_y_start) + py * eff_scale_y)),
                )
                for (px, py) in work_pts
            ]
            all_polylines.append(full_pts)

            x_norm = float(np.clip((near_x - cal_center_work) / half_roi_w, -1.0, 1.0))

            if side == settings.BOUNDARY_SIDE_LEFT:
                margin = max(0.0, min(1.0, -x_norm))
                if left_border_x_norm is None or x_norm > left_border_x_norm:
                    left_border_x_norm = x_norm
                    left_border_points = full_pts
            elif side == settings.BOUNDARY_SIDE_RIGHT:
                margin = max(0.0, min(1.0, x_norm))
                if right_border_x_norm is None or x_norm < right_border_x_norm:
                    right_border_x_norm = x_norm
                    right_border_points = full_pts
            else:
                margin = max(0.0, min(1.0, abs(x_norm)))

            if best_candidate is None or margin < best_candidate[0]:
                best_candidate = (margin, side, x_norm, slope_rad, float(area))

        # Bridge small glare gaps between collinear solid borders and asymmetric edge fragments
        if wall_segments or len(asymmetric_fragments) >= settings.MIN_POINTS_FOR_SLOPE:
            bridged_any = cls._bridge_collinear_wall_gaps(
                solid_wall_mask=solid_wall_mask,
                wall_segments=wall_segments,
                asymmetric_fragments=asymmetric_fragments,
                roi_w=roi_w,
            )
            if bridged_any and best_candidate is None and asymmetric_fragments:
                # Re-anchor best_candidate when glare split an entire border into collinear fragments
                _, _, _, _, _, f_side, f_near, _, f_slope = asymmetric_fragments[0]
                f_x_norm = float(np.clip((f_near[0] - cal_center_work) / half_roi_w, -1.0, 1.0))
                f_margin = max(0.0, min(1.0, abs(f_x_norm)))
                best_candidate = (f_margin, f_side, f_x_norm, f_slope, float(settings.BOUNDARY_MIN_AREA_PX))

        if best_candidate is None:
            return RoadBoundaryObservation(drivable_corridor_mask=full_open_mask)

        # Build opaque-wall drivable corridor mask (upward ray-cast intersected with bumper flood-fill)
        drivable_mask, front_wall_dist, open_bias = cls._build_wall_occlusion_mask(
            solid_wall_mask=solid_wall_mask,
            cal_center_work=cal_center_work,
        )
        if drivable_mask.shape[:2] != (full_h, full_w):
            drivable_mask = cv2.resize(
                drivable_mask,
                (full_w, full_h),
                interpolation=cv2.INTER_NEAREST,
            )

        margin, side, x_norm, slope_rad, _ = best_candidate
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
            Tuple[int, int, int, int, np.ndarray, str, Tuple[float, float], Tuple[float, float], float]
        ],
        roi_w: int,
    ) -> bool:
        """Bridge small glare gaps between collinear solid borders and asymmetric edge fragments.

        input: solid_wall_mask (np.ndarray uint8), wall_segments (list), asymmetric_fragments (list), roi_w (int)
        output: True if any collinear border gap was bridged into solid_wall_mask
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
            _, _, _, _, _, f_side, f_near, f_far, f_ang = frag
            all_segs.append((f_near, f_far, f_ang, f_side, frag_idx))

        bridged = False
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
                        fbx, fy0, fx1, fy1, fsub, _, _, _, _ = asymmetric_fragments[f_idx]
                        solid_wall_mask[fy0:fy1, fbx:fx1][fsub] = settings.BINARY_MASK_MAX_VAL
                w_scale = max(1, int(round(float(roi_w) / settings.VISION_REF_WIDTH_PX)))
                cv2.line(
                    solid_wall_mask,
                    (int(round(ep_a[0])), int(round(ep_a[1]))),
                    (int(round(ep_b[0])), int(round(ep_b[1]))),
                    settings.BINARY_MASK_MAX_VAL,
                    settings.BOUNDARY_COLLINEAR_LINK_THICKNESS_PX * w_scale,
                )
                bridged = True
        return bridged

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
    ) -> List[Tuple[float, float]]:
        """Sample an ordered bottom-to-top centerline spine along one solid border component.

        input: comp_sub (np.ndarray boolean bounding mask), bx (int left offset), by (int top offset)
        output: bottom-to-top list of (x_work, y_work) spine coordinates
        """
        bh, bw = comp_sub.shape[:2]
        if bh <= 0 or bw <= 0:
            return []

        if bh >= bw:
            n_samples = min(bh, settings.BOUNDARY_MAX_GUARDRAIL_POINTS)
            rows = np.linspace(bh - 1, 0, n_samples, dtype=np.int32)
            sampled = comp_sub[rows]
            counts = sampled.sum(axis=1)
            max_row_w = max(
                settings.DASH_EDGE_MARGIN_PX * 2,
                int(round(float(bw) * settings.BOUNDARY_SPINE_MAX_ROW_WIDTH_RATIO)),
            )
            narrow_valid = (counts > 0) & (counts <= max_row_w)
            valid = narrow_valid if np.count_nonzero(narrow_valid) >= settings.MIN_POINTS_FOR_SLOPE else (counts > 0)
            if not np.any(valid):
                return []
            x_coords = np.arange(bw, dtype=np.float32)
            mean_xs = (sampled[valid].astype(np.float32) @ x_coords) / counts[valid]
            valid_rows = rows[valid]
            return [
                (float(bx) + float(mx), float(by + int(r)))
                for mx, r in zip(mean_xs.tolist(), valid_rows.tolist())
            ]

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
        pts_h: List[Tuple[float, float]] = [
            (float(bx + int(c)), float(by) + float(my))
            for c, my in zip(valid_cols.tolist(), mean_ys.tolist())
        ]
        pts_h.sort(key=lambda pt: pt[1], reverse=True)
        return pts_h
