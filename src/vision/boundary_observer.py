"""Color-agnostic secondary solid road boundary observer strictly separated from dashed tracking.

input: PreprocessOutput (binary marking mask, isolated road mask, ROI scaling metadata)
output: RoadBoundaryObservation containing visibility, side, normalized position, slope, margin, and guardrail polylines
"""

import math
from typing import List, Tuple

import cv2
import numpy as np

from src.config import settings
from src.vision.models import PreprocessOutput, RoadBoundaryObservation


class RoadBoundaryObserver:
    """Observes continuous solid outer road borders without altering dashed center-line tracking.

    input: none
    output: initialized stateless RoadBoundaryObserver
    """

    @classmethod
    def observe(
        cls,
        pre: PreprocessOutput,
        frame_width: int,
        camera_center_offset_pct: float = settings.DEFAULT_CAMERA_CENTER_OFFSET_PCT,
    ) -> RoadBoundaryObservation:
        """Detect solid outer road borders and compute guardrail clearance, side, and orientation.

        input: pre (PreprocessOutput), frame_width (int), camera_center_offset_pct (float)
        output: RoadBoundaryObservation for the nearest safety-critical solid border and all guardrails
        """
        marking_mask = pre.marking_mask
        road_mask = pre.road_mask
        roi_h, roi_w = marking_mask.shape[:2]
        if roi_h <= 1 or roi_w <= 1:
            return RoadBoundaryObservation()

        active_top_y = int(round(float(roi_h) * settings.FAR_FIELD_IGNORE_TOP_RATIO))
        active_h = max(1, roi_h - active_top_y)
        active_markings = marking_mask[active_top_y:roi_h, 0:roi_w]

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            active_markings,
            connectivity=settings.CONNECTED_COMPONENTS_CONNECTIVITY,
        )
        if num_labels <= 1:
            return RoadBoundaryObservation()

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
        probe_px = max(settings.DASH_EDGE_MARGIN_PX, int(round(float(roi_w) * settings.BOUNDARY_FLANK_PROBE_RATIO)))

        best_candidate: Tuple[float, str, float, float, float] | None = None
        all_polylines: List[List[Tuple[int, int]]] = []

        for cid in range(1, num_labels):
            bx = int(stats[cid, cv2.CC_STAT_LEFT])
            by_rel = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])

            if area < settings.BOUNDARY_MIN_AREA_PX:
                continue

            w_ratio = float(bw) / float(max(1, roi_w))
            h_ratio = float(bh) / float(max(1, active_h))
            area_ratio = float(area) / roi_area
            approx_perim_ratio = (2.0 * float(bw + bh)) / float(max(1, roi_w))

            # Select strictly continuous solid-border components (inverse of discrete dash bounds)
            is_solid = (
                w_ratio > settings.DASH_MAX_WIDTH_RATIO
                or h_ratio > settings.DASH_MAX_HEIGHT_RATIO
                or area_ratio > settings.DASH_MAX_AREA_RATIO
                or approx_perim_ratio > settings.DASH_MAX_PERIMETER_RATIO
            )
            if not is_solid:
                continue

            by = by_rel + active_top_y
            y0 = max(0, by)
            y1 = min(roi_h, by + bh)
            if y1 <= y0:
                continue

            # Classify LEFT vs RIGHT border by drivable road-flank asymmetry
            lx0 = max(0, bx - probe_px)
            lx1 = max(0, bx)
            rx0 = min(roi_w, bx + bw)
            rx1 = min(roi_w, bx + bw + probe_px)
            left_road = float(np.mean(road_bool[y0:y1, lx0:lx1])) if lx1 > lx0 else 0.0
            right_road = float(np.mean(road_bool[y0:y1, rx0:rx1])) if rx1 > rx0 else 0.0
            cx = float(centroids[cid, 0])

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

            comp_sub = labels[by_rel : by_rel + bh, bx : min(roi_w, bx + bw)] == cid
            work_pts = cls._sample_component_spine(
                comp_sub=comp_sub,
                bx=bx,
                by=by,
            )
            if len(work_pts) < settings.MIN_POINTS_FOR_SLOPE:
                continue

            full_pts: List[Tuple[int, int]] = [
                (
                    int(round(float(np.clip(px * pre.scale_x, 0.0, float(frame_width - 1))))),
                    int(round(float(pre.roi_y_start) + py * pre.scale_y)),
                )
                for (px, py) in work_pts
            ]
            all_polylines.append(full_pts)

            # Bottom-most point (closest to bumper) determines immediate clearance margin
            near_x, near_y = work_pts[0]
            far_x, far_y = work_pts[-1]
            x_norm = float(np.clip((near_x - cal_center_work) / half_roi_w, -1.0, 1.0))
            dy_up = max(1.0, near_y - far_y)
            slope_rad = math.atan2(far_x - near_x, dy_up)

            if side == settings.BOUNDARY_SIDE_LEFT:
                margin = max(0.0, min(1.0, -x_norm))
            elif side == settings.BOUNDARY_SIDE_RIGHT:
                margin = max(0.0, min(1.0, x_norm))
            else:
                margin = max(0.0, min(1.0, abs(x_norm)))

            if best_candidate is None or margin < best_candidate[0]:
                best_candidate = (margin, side, x_norm, slope_rad, float(area))

        if best_candidate is None:
            return RoadBoundaryObservation()

        margin, side, x_norm, slope_rad, _ = best_candidate
        return RoadBoundaryObservation(
            boundary_visible=True,
            boundary_side=side,
            boundary_x_norm=x_norm,
            boundary_slope=slope_rad,
            boundary_margin=margin,
            guardrail_polylines=all_polylines,
        )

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
            pts: List[Tuple[float, float]] = []
            for r in rows:
                xs = np.flatnonzero(comp_sub[r])
                if xs.size > 0:
                    pts.append((float(bx) + float(np.mean(xs)), float(by + int(r))))
            return pts

        # Predominantly horizontal border (e.g. 90-degree corner end-wall): sample left-to-right or by y
        n_samples = min(bw, settings.BOUNDARY_MAX_GUARDRAIL_POINTS)
        cols = np.linspace(0, bw - 1, n_samples, dtype=np.int32)
        pts_h: List[Tuple[float, float]] = []
        for c in cols:
            ys = np.flatnonzero(comp_sub[:, c])
            if ys.size > 0:
                pts_h.append((float(bx + int(c)), float(by) + float(np.mean(ys))))
        pts_h.sort(key=lambda pt: pt[1], reverse=True)
        return pts_h
