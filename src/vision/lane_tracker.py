"""Pure Dashed-Center-Line blob detector and bottom-up nearest-neighbor chainer.

Description:
    Tracks ONLY genuine discrete dashed center-line markings bottom-up without
    relying on or hallucinating solid outer road borders. Uses color-agnostic
    connected-component geometry filtering (width, height, area, and bilateral
    road-surface flank symmetry calibrated from real RC car footage) to reject
    solid outer borders, horizontal mat boundaries, shadows, shoes, and floor
    tile grout lines, then chains consecutive dashes upward (P_0 -> P_1 -> ...)
    within a strict perspective-scaled step radius and forward cone angle.
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import settings
from src.config.settings import ChassisKinematicsProfile
from src.vision.ground_plane import GroundPlaneProjector
from src.vision.models import (
    LaneTrackingResult,
    PreprocessOutput,
    RoadBoundaryObservation,
    StripObservation,
)


@dataclass(frozen=True)
class DashBlob:
    """Validated discrete center-dash candidate in working-ROI coordinates.

    Description:
        Represents one connected component that passed perspective geometry
        bounds and bilateral road-surface flank symmetry checks.

    Args:
        cx (float): Centroid x-coordinate in working ROI pixels.
        cy (float): Centroid y-coordinate in working ROI pixels (larger = closer).
        width (float): Bounding-box width in working ROI pixels.
        height (float): Bounding-box height in working ROI pixels.
        area (float): Pixel area in working ROI pixels.
        min_flank_road (float): Minimum road coverage across left/right flanks [0, 1].
    """

    cx: float
    cy: float
    width: float
    height: float
    area: float
    min_flank_road: float


class BottomUpLaneTracker:
    """Pure Dashed-Center-Line tracker using blob filtering and bottom-up chaining.

    Description:
        Extracts discrete center dashes strictly surrounded by drivable road
        surface on both sides, locks onto the bottom-most active lane anchor
        dash (with temporal continuity to reject adjacent track loops), chains
        dashes upward inside a tight forward cone, and maintains brief turn
        memory during temporary blind-corner occlusions.
    """

    def __init__(self) -> None:
        """Initialize temporal anchor continuity and blind-corner turn memory.

        Description:
            Starts unanchored until the first frame establishes a valid dashed
            center-line chain.

        Args:
            None.

        Returns:
            None.
        """
        self._last_anchor_full: Optional[Tuple[float, float]] = None
        self._last_center_points: List[Tuple[int, int]] = []
        self._last_slope_dx_dy: float = 0.0
        self._blind_frames: int = 0
        self._last_known_lane_side: float = 0.0
        self._last_chain_len: int = 0

    def reset(self) -> None:
        """Reset all temporal anchor and turn-memory history.

        Description:
            Should be invoked when switching videos, restarting simulation, or
            changing track themes.

        Args:
            None.

        Returns:
            None.
        """
        self._last_anchor_full = None
        self._last_center_points = []
        self._last_slope_dx_dy = 0.0
        self._blind_frames = 0
        self._last_known_lane_side = 0.0
        self._last_chain_len = 0

    def track(
        self,
        pre: PreprocessOutput,
        frame_width: int,
        camera_center_offset_pct: float = settings.DEFAULT_CAMERA_CENTER_OFFSET_PCT,
        drivable_corridor_mask: Optional[np.ndarray] = None,
        boundary: Optional[RoadBoundaryObservation] = None,
        prior_center_x_norm: Optional[float] = None,
        chassis_profile: Optional[ChassisKinematicsProfile] = None,
        lane_width_ratio: Optional[float] = None,
        extract_rejected_contours: bool = True,
    ) -> LaneTrackingResult:
        """Detect unoccluded Near-PID center dashes inside drivable_corridor_mask, validate mat surface, or reconstruct from dual borders.

        input: pre (PreprocessOutput), frame_width (int), camera_center_offset_pct (float), drivable_corridor_mask (Optional[np.ndarray]), boundary (Optional[RoadBoundaryObservation]), prior_center_x_norm (Optional[float]), chassis_profile (Optional[ChassisKinematicsProfile]), lane_width_ratio (Optional[float]), extract_rejected_contours (bool)
        output: LaneTrackingResult with surface-validated chained dashes, dual-border midpoint reconstruction, or hold-only fallback
        """
        marking_mask = pre.marking_mask
        road_mask = pre.road_mask
        roi_h, roi_w = marking_mask.shape[:2]
        scale_x = pre.scale_x
        scale_y = pre.scale_y
        w_scale = max(1.0, float(roi_w) / settings.VISION_REF_WIDTH_PX)
        area_scale = w_scale * w_scale

        active_top_y = int(round(float(roi_h) * settings.FAR_FIELD_IGNORE_TOP_RATIO))
        active_h = max(1, roi_h - active_top_y)

        rejected_borders: List[np.ndarray] = (
            self._extract_rejected_border_contours(
                marking_mask=marking_mask,
                active_top_y=active_top_y,
                active_h=active_h,
                roi_w=roi_w,
                roi_y_start=pre.roi_y_start,
                scale_x=scale_x,
                scale_y=scale_y,
            )
            if extract_rejected_contours
            else []
        )
        # Apply opaque solid-border occlusion mask strictly BEFORE dash extraction
        if drivable_corridor_mask is not None and drivable_corridor_mask.shape[:2] == marking_mask.shape[:2]:
            dash_source_mask = cv2.bitwise_and(marking_mask, drivable_corridor_mask)
            solid_border_bool = drivable_corridor_mask == 0
        else:
            dash_source_mask = marking_mask
            solid_border_bool = self._build_solid_border_mask(
                marking_mask=marking_mask,
                active_top_y=active_top_y,
                active_h=active_h,
                roi_w=roi_w,
            )

        road_bool = road_mask > 0
        dash_blobs = self._extract_dash_blobs(
            marking_mask=dash_source_mask,
            road_mask=road_mask,
            active_top_y=active_top_y,
            active_h=active_h,
            roi_w=roi_w,
            roi_gray=pre.roi_gray,
            road_luma=pre.road_luminance,
            polarity=pre.detected_polarity,
            road_bool_precomputed=road_bool,
        )

        center_frac = 0.5 + (camera_center_offset_pct / settings.PERCENT_SCALE)
        cal_center_work = float(roi_w) * float(
            np.clip(
                center_frac,
                settings.CAMERA_CENTER_FRACTION_MIN,
                settings.CAMERA_CENTER_FRACTION_MAX,
            )
        )
        cal_center_full = float(frame_width) * float(
            np.clip(
                center_frac,
                settings.CAMERA_CENTER_FRACTION_MIN,
                settings.CAMERA_CENTER_FRACTION_MAX,
            )
        )
        effective_lane_ratio = (
            float(lane_width_ratio)
            if lane_width_ratio is not None
            else (settings.PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO * 2.0)
        )

        if not dash_blobs:
            recon = self._reconstruct_from_dual_borders(
                pre=pre,
                boundary=boundary,
                frame_width=frame_width,
                cal_center_full=cal_center_full,
                effective_lane_ratio=effective_lane_ratio,
                rejected_borders=rejected_borders,
            )
            if recon is not None:
                return recon
            fallback = self._build_turn_memory_fallback(frame_width)
            fallback.rejected_border_contours = rejected_borders
            return fallback

        prev_anchor_work: Optional[Tuple[float, float]] = None
        if self._last_anchor_full is not None:
            prev_anchor_work = (
                self._last_anchor_full[0] / max(settings.EPSILON_SAFE_DIV, scale_x),
                (self._last_anchor_full[1] - float(pre.roi_y_start))
                / max(settings.EPSILON_SAFE_DIV, scale_y),
            )

        prior_x_work: Optional[float] = None
        if prior_center_x_norm is not None:
            half_lane_work = float(roi_w) * effective_lane_ratio * 0.5
            prior_x_work = cal_center_work + float(prior_center_x_norm) * half_lane_work

        # Strict corridor lateral bound: reject any off-road blob (camel sign / corner text) outside tracked borders
        dash_blobs = self._filter_blobs_inside_corridor(
            blobs=dash_blobs,
            boundary=boundary,
            roi_y_start=pre.roi_y_start,
            scale_x=scale_x,
            scale_y=scale_y,
            prior_x_work=prior_x_work,
            roi_w=roi_w,
        )
        if not dash_blobs:
            recon = self._reconstruct_from_dual_borders(
                pre=pre,
                boundary=boundary,
                frame_width=frame_width,
                cal_center_full=cal_center_full,
                effective_lane_ratio=effective_lane_ratio,
                rejected_borders=rejected_borders,
            )
            if recon is not None:
                return recon
            fallback = self._build_turn_memory_fallback(frame_width)
            fallback.rejected_border_contours = rejected_borders
            return fallback

        prev_slope_rad: Optional[float] = (
            math.atan(self._last_slope_dx_dy)
            if self._last_chain_len >= settings.MIN_POINTS_FOR_SLOPE
            else None
        )
        chain = self._chain_dashes_bottom_up(
            blobs=dash_blobs,
            cal_center_work=cal_center_work,
            prev_anchor_work=prev_anchor_work,
            roi_h=roi_h,
            roi_w=roi_w,
            active_top_y=active_top_y,
            road_bool=road_bool,
            solid_border_bool=solid_border_bool,
            prev_slope_rad=prev_slope_rad,
            prior_x_work=prior_x_work,
        )
        if not chain:
            recon = self._reconstruct_from_dual_borders(
                pre=pre,
                boundary=boundary,
                frame_width=frame_width,
                cal_center_full=cal_center_full,
                effective_lane_ratio=effective_lane_ratio,
                rejected_borders=rejected_borders,
            )
            if recon is not None:
                return recon
            fallback = self._build_turn_memory_fallback(frame_width)
            fallback.rejected_border_contours = rejected_borders
            return fallback

        # Verify ground-plane dash periodicity so disconnected distant parallel loops cannot hijack
        frame_height = pre.roi_y_end
        chain = self._verify_dash_periodicity(
            chain=chain,
            frame_width=frame_width,
            frame_height=frame_height,
            roi_y_start=pre.roi_y_start,
            scale_x=scale_x,
            scale_y=scale_y,
            camera_center_offset_pct=camera_center_offset_pct,
            chassis_profile=chassis_profile,
        )
        # Strict Near-PID Zone Gate with acquire/hold hysteresis:
        # require lower NEAR_PID_ZONE_RATIO (0.54) to acquire a new chain or when a front wall is ahead;
        # hold an already-locked multi-dash chain up to NEAR_PID_ZONE_HOLD_RATIO (0.60) across bottom-dash exits.
        open_road_ahead = (
            boundary is None
            or not boundary.boundary_visible
            or boundary.front_wall_distance_norm >= settings.FRONT_WALL_TURN_DIST_NORM
        )
        active_near_zone_ratio = (
            settings.NEAR_PID_ZONE_HOLD_RATIO
            if (
                self._last_chain_len >= settings.MIN_POINTS_FOR_SLOPE
                and len(chain) >= settings.MIN_POINTS_FOR_SLOPE
                and open_road_ahead
            )
            else settings.NEAR_PID_ZONE_RATIO
        )
        near_pid_y_min_work = float(roi_h) * (1.0 - active_near_zone_ratio)
        has_near_pid_anchor = bool(chain) and (chain[0].cy >= near_pid_y_min_work)
        min_single_confirm_area = (
            float(settings.DASH_MIN_AREA_PX * settings.DASH_SOLIDITY_MIN_AREA_FACTOR) * area_scale
        )
        single_is_edge_or_wall_artifact = False
        if len(chain) == 1:
            edge_dx = abs(chain[0].cx - cal_center_work)
            front_wall_close = (
                boundary is not None
                and boundary.boundary_visible
                and boundary.front_wall_distance_norm < settings.DASH_SINGLE_MIN_FRONT_WALL_DIST
            )
            single_is_edge_or_wall_artifact = (
                edge_dx > float(roi_w) * settings.DASH_SINGLE_MAX_EDGE_OFFSET_RATIO
                or front_wall_close
            )
        if not chain or not has_near_pid_anchor or single_is_edge_or_wall_artifact or (
            len(chain) < settings.MIN_POINTS_FOR_SLOPE
            and self._last_chain_len < settings.MIN_POINTS_FOR_SLOPE
            and chain[0].area < min_single_confirm_area
        ):
            if not has_near_pid_anchor:
                # Far-only dashes outside Near-PID zone are strictly rejected; allow dual-border midpoint fallback
                recon = self._reconstruct_from_dual_borders(
                    pre=pre,
                    boundary=boundary,
                    frame_width=frame_width,
                    cal_center_full=cal_center_full,
                    effective_lane_ratio=effective_lane_ratio,
                    rejected_borders=rejected_borders,
                )
                if recon is not None:
                    return recon
                self._blind_frames += 1
                if self._blind_frames > settings.MAX_BLIND_FRAMES_MEMORY:
                    self._last_chain_len = 0
                return LaneTrackingResult(
                    detected=False,
                    using_turn_memory=False,
                    confidence=0.0,
                    center_points=[],
                    left_boundary=[],
                    right_boundary=[],
                    dashed_points=[],
                    observations=[],
                    near_border_proximity=0.0,
                    last_known_lane_side=self._last_known_lane_side,
                    rejected_border_contours=rejected_borders,
                    near_dashed_valid=False,
                )
            fallback = self._build_turn_memory_fallback(frame_width)
            fallback.rejected_border_contours = rejected_borders
            return fallback

        # Polarity-aware mat surface validation on original HSV pixels flanking the candidate chain
        chain_work_pts = [(blob.cx, blob.cy) for blob in chain]
        if not self._validate_mat_surface(
            roi_hsv=pre.roi_hsv,
            polarity=pre.detected_polarity,
            work_points=chain_work_pts,
            roi_w=roi_w,
            lane_width_ratio=effective_lane_ratio,
        ):
            self._last_chain_len = 0
            return LaneTrackingResult(
                detected=False,
                using_turn_memory=False,
                confidence=0.0,
                center_points=[],
                left_boundary=[],
                right_boundary=[],
                dashed_points=[],
                observations=[],
                near_border_proximity=0.0,
                last_known_lane_side=self._last_known_lane_side,
                rejected_border_contours=rejected_borders,
                near_dashed_valid=False,
            )

        self._blind_frames = 0
        self._last_chain_len = len(chain)

        # Scale chained dash centroids cleanly back to full display frame coordinates
        dashed_points: List[Tuple[int, int]] = []
        observations: List[StripObservation] = []
        for blob in chain:
            fx = float(np.clip(blob.cx * scale_x, 0.0, float(frame_width - 1)))
            fy = float(pre.roi_y_start) + blob.cy * scale_y
            ix = int(round(fx))
            iy = int(round(fy))
            dashed_points.append((ix, iy))
            observations.append(
                StripObservation(
                    y_full=iy,
                    left_x=None,
                    dash_x=fx,
                    right_x=None,
                    center_x=fx,
                    estimated_half_width=float(frame_width)
                    * settings.PERSPECTIVE_BOTTOM_HALF_WIDTH_RATIO,
                    confidence=blob.min_flank_road,
                )
            )

        # Build clean yellow center trajectory strictly from the chained dashes
        if len(dashed_points) >= settings.MIN_POINTS_FOR_SLOPE:
            center_points = list(dashed_points)
            p0 = dashed_points[0]
            p1 = dashed_points[1]
            dy_near = max(1.0, float(p0[1] - p1[1]))
            inst_slope = float(p1[0] - p0[0]) / dy_near
            alpha = settings.LANE_SMOOTHING_ALPHA
            self._last_slope_dx_dy = (1.0 - alpha) * self._last_slope_dx_dy + alpha * inst_slope
            overall_conf = float(
                np.clip(
                    settings.DASH_CONF_BASE_MULTI
                    + settings.DASH_CONF_PER_BLOB_WEIGHT * float(len(dashed_points) - 1),
                    0.0,
                    1.0,
                )
            )
        else:
            # Single visible dash: project short continuation along last known slope
            p0 = dashed_points[0]
            synth_dy = max(
                float(settings.SIM_MIN_MAT_THICKNESS_PX),
                float(pre.roi_y_end - pre.roi_y_start) * settings.DASH_SINGLE_SYNTH_DY_RATIO,
            )
            synth_x = int(
                round(
                    float(
                        np.clip(
                            float(p0[0]) + self._last_slope_dx_dy * synth_dy,
                            0.0,
                            float(frame_width - 1),
                        )
                    )
                )
            )
            synth_y = max(pre.roi_y_start, int(round(float(p0[1]) - synth_dy)))
            center_points = [p0, (synth_x, synth_y)]
            overall_conf = settings.DASH_CONF_MIN_SINGLE

        # Update temporal anchor & lane-side memory from bottom-most chained dash P_0
        anchor_x = float(dashed_points[0][0])
        anchor_y = float(dashed_points[0][1])
        self._last_anchor_full = (anchor_x, anchor_y)
        self._last_center_points = center_points

        cal_center_full = float(frame_width) * float(
            np.clip(
                center_frac,
                settings.CAMERA_CENTER_FRACTION_MIN,
                settings.CAMERA_CENTER_FRACTION_MAX,
            )
        )
        norm_span = max(
            settings.MIN_RECONSTRUCTED_HALF_WIDTH_PX,
            float(frame_width) * settings.DASH_BORDER_PROXIMITY_NORM_RATIO,
        )
        near_border_proximity = float(
            min(
                settings.MAX_BORDER_PROXIMITY_METRIC,
                abs(anchor_x - cal_center_full) / norm_span,
            )
        )
        if abs(anchor_x - cal_center_full) > settings.MIN_RECONSTRUCTED_HALF_WIDTH_PX:
            self._last_known_lane_side = 1.0 if anchor_x > cal_center_full else -1.0

        near_pid_y_min_full = float(pre.roi_y_start) + near_pid_y_min_work * scale_y
        near_dashed_points = [pt for pt in dashed_points if float(pt[1]) >= near_pid_y_min_full]
        far_preview_points = [pt for pt in dashed_points if float(pt[1]) < near_pid_y_min_full]

        return LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=overall_conf,
            center_points=center_points,
            left_boundary=[],
            right_boundary=[],
            dashed_points=dashed_points,
            observations=observations,
            near_border_proximity=near_border_proximity,
            last_known_lane_side=self._last_known_lane_side,
            rejected_border_contours=rejected_borders,
            near_dashed_valid=True,
            near_dashed_points=near_dashed_points,
            far_preview_points=far_preview_points,
        )

    @staticmethod
    def _extract_dash_blobs(
        marking_mask: np.ndarray,
        road_mask: np.ndarray,
        active_top_y: int,
        active_h: int,
        roi_w: int,
        roi_gray: Optional[np.ndarray] = None,
        road_luma: Optional[float] = None,
        polarity: Optional[str] = None,
        road_bool_precomputed: Optional[np.ndarray] = None,
    ) -> List[DashBlob]:
        """Extract genuine center-dash connected components while rejecting borders and text.

        input: marking_mask (np.ndarray), road_mask (np.ndarray), active_top_y (int), active_h (int), roi_w (int), roi_gray (Optional[np.ndarray]), road_luma (Optional[float]), polarity (Optional[str]), road_bool_precomputed (Optional[np.ndarray])
        output: validated discrete DashBlob candidates sorted bottom-to-top
        """
        roi_h = marking_mask.shape[0]
        active_markings = marking_mask[active_top_y:roi_h, 0:roi_w]
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            active_markings,
            connectivity=settings.CONNECTED_COMPONENTS_CONNECTIVITY,
        )
        if num_labels <= 1:
            return []

        road_bool = road_bool_precomputed if road_bool_precomputed is not None else (road_mask > 0)
        roi_area = float(max(1, roi_w * active_h))
        w_scale = max(1.0, float(roi_w) / settings.VISION_REF_WIDTH_PX)
        area_scale = w_scale * w_scale
        pad_in = max(1, int(round(float(roi_w) * settings.DASH_FLANK_PROBE_INNER_RATIO)))
        pad_out = max(
            pad_in + settings.DASH_EDGE_MARGIN_PX,
            int(round(float(roi_w) * settings.DASH_FLANK_PROBE_OUTER_RATIO)),
        )

        far_band_end_rel = int(round(float(active_h) * settings.FAR_ZONE_Y_END_RATIO))
        min_solidity_area = int(
            round(float(settings.DASH_MIN_AREA_PX * settings.DASH_SOLIDITY_MIN_AREA_FACTOR) * area_scale)
        )
        scaled_min_area = int(round(float(settings.DASH_MIN_AREA_PX) * area_scale))
        scaled_far_min_area = int(round(float(settings.DASH_FAR_MIN_AREA_PX) * area_scale))
        scaled_min_w = max(settings.DASH_MIN_WIDTH_PX, int(round(float(settings.DASH_MIN_WIDTH_PX) * w_scale)))
        scaled_min_h = max(settings.DASH_MIN_HEIGHT_PX, int(round(float(settings.DASH_MIN_HEIGHT_PX) * w_scale)))
        blobs: List[DashBlob] = []
        for cid in range(1, num_labels):
            bx = int(stats[cid, cv2.CC_STAT_LEFT])
            by_rel = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])

            in_far_zone = by_rel < far_band_end_rel
            min_area = scaled_far_min_area if in_far_zone else scaled_min_area
            min_w = settings.DASH_FAR_MIN_WIDTH_PX if in_far_zone else scaled_min_w
            min_h = settings.DASH_FAR_MIN_HEIGHT_PX if in_far_zone else scaled_min_h

            if area < min_area or bw < min_w or bh < min_h:
                continue

            w_ratio = float(bw) / float(max(1, roi_w))
            h_ratio = float(bh) / float(max(1, active_h))
            area_ratio = float(area) / roi_area
            approx_perim_ratio = (2.0 * float(bw + bh)) / float(max(1, roi_w))
            aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))

            # Reject long continuous solid borders, horizontal mat boundaries, thin slivers, and shadows
            if (
                w_ratio > settings.DASH_MAX_WIDTH_RATIO
                or h_ratio > settings.DASH_MAX_HEIGHT_RATIO
                or area_ratio > settings.DASH_MAX_AREA_RATIO
                or approx_perim_ratio > settings.DASH_MAX_PERIMETER_RATIO
                or aspect > settings.DASH_MAX_ASPECT_RATIO
            ):
                continue

            by = by_rel + active_top_y
            y0 = max(0, by)
            y1 = min(roi_h, by + bh)
            x0 = max(0, bx)
            x1 = min(roi_w, bx + bw)
            if y1 <= y0 or x1 <= x0:
                continue

            comp_mask = labels[by_rel : by_rel + (y1 - y0), x0:x1] == cid

            # Peak local contrast filter: reject faint bare-floor dust smudges
            if roi_gray is not None and road_luma is not None and np.any(comp_mask):
                patch_gray = roi_gray[y0:y1, x0:x1]
                if polarity == settings.POLARITY_LIGHT_ON_DARK:
                    peak_contrast = float(np.max(patch_gray[comp_mask])) - float(road_luma)
                else:
                    peak_contrast = float(road_luma) - float(np.min(patch_gray[comp_mask]))
                if peak_contrast < settings.DASH_MIN_PEAK_CONTRAST:
                    continue

            # Reject ragged/hollow multi-stroke characters (#2) and irregular floor smudges
            fill_ratio = float(area) / float(max(1, bw * bh))
            if area >= min_solidity_area and fill_ratio < settings.DASH_MIN_FILL_RATIO:
                continue

            # Convex-hull solidity filter: reject handwritten '#2' multi-stroke characters & clutter
            # (Since convex_hull_area <= bw*bh, fill_ratio >= DASH_MIN_SOLIDITY guarantees solidity passes!)
            if (
                area >= min_solidity_area
                and fill_ratio < settings.DASH_MIN_SOLIDITY
                and np.any(comp_mask)
            ):
                sub_u8 = comp_mask.astype(np.uint8) * settings.BINARY_MASK_MAX_VAL
                cnts, _ = cv2.findContours(sub_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    largest_cnt = max(cnts, key=cv2.contourArea)
                    hull = cv2.convexHull(largest_cnt)
                    hull_poly_area = float(cv2.contourArea(hull))
                    hull_perim = float(cv2.arcLength(hull, True))
                    hull_lattice_area = max(1.0, hull_poly_area + 0.5 * hull_perim + 1.0)
                    solidity = float(area) / hull_lattice_area
                    if solidity < settings.DASH_MIN_SOLIDITY:
                        continue

            # Probe drivable road surface on BOTH left and right flanks of this blob
            lx0 = max(0, bx - pad_out)
            lx1 = max(0, bx - pad_in)
            rx0 = min(roi_w, bx + bw + pad_in)
            rx1 = min(roi_w, bx + bw + pad_out)

            has_left_probe = (lx1 - lx0) >= settings.DASH_MIN_WIDTH_PX
            has_right_probe = (rx1 - rx0) >= settings.DASH_MIN_WIDTH_PX
            band_h_f = float(max(1, y1 - y0))
            left_road = (
                float(np.count_nonzero(road_bool[y0:y1, lx0:lx1])) / (band_h_f * float(lx1 - lx0))
                if has_left_probe
                else 0.0
            )
            right_road = (
                float(np.count_nonzero(road_bool[y0:y1, rx0:rx1])) / (band_h_f * float(rx1 - rx0))
                if has_right_probe
                else 0.0
            )

            if has_left_probe and has_right_probe:
                min_flank = min(left_road, right_road)
                asymmetry = abs(left_road - right_road)
                if (
                    min_flank < settings.DASH_FLANK_MIN_ROAD_RATIO
                    or asymmetry > settings.DASH_FLANK_MAX_ASYMMETRY
                ):
                    continue
            else:
                # Dash exiting extreme frame edge mid-90-deg turn: require strict dash size & inner road
                inner_road = right_road if not has_left_probe else left_road
                if (
                    inner_road < settings.DASH_EDGE_EXEMPT_MIN_ROAD_RATIO
                    or h_ratio > settings.DASH_EDGE_EXEMPT_MAX_HEIGHT_RATIO
                    or w_ratio > settings.DASH_EDGE_EXEMPT_MAX_WIDTH_RATIO
                ):
                    continue
                min_flank = inner_road

            # Probe drivable road surface directly ABOVE candidate dash to reject horizontal outer-border
            # fragments sitting right at the mat-to-floor boundary (where floor lies immediately above)
            top_probe_h = max(
                settings.DASH_MIN_HEIGHT_PX,
                int(round(float(active_h) * settings.DASH_TOP_FLANK_PROBE_RATIO)),
            )
            ty0 = max(0, y0 - top_probe_h)
            if (y0 - ty0) >= settings.DASH_MIN_HEIGHT_PX:
                top_slice = road_bool[ty0:y0, x0:x1]
                top_road = float(np.count_nonzero(top_slice)) / float(max(1, top_slice.size))
                if top_road < settings.DASH_TOP_FLANK_MIN_ROAD_RATIO:
                    continue

            cx = float(centroids[cid, 0])
            cy = float(centroids[cid, 1]) + float(active_top_y)
            blobs.append(
                DashBlob(
                    cx=cx,
                    cy=cy,
                    width=float(bw),
                    height=float(bh),
                    area=float(area),
                    min_flank_road=min_flank,
                )
            )

        # Sort bottom-to-top (largest y first = closest to car)
        blobs.sort(key=lambda b: b.cy, reverse=True)
        return blobs

    @staticmethod
    def _validate_mat_surface(
        roi_hsv: Optional[np.ndarray],
        polarity: str,
        work_points: List[Tuple[float, float]],
        roi_w: int,
        lane_width_ratio: float,
    ) -> bool:
        """Verify original HSV pixels flanking candidate center points belong to a valid neutral track mat.

        input: roi_hsv (Optional[np.ndarray]), polarity (str), work_points (List[Tuple[float, float]]), roi_w (int), lane_width_ratio (float)
        output: True if flanking road surface matches expected neutral mat for the active polarity
        """
        if roi_hsv is None or not work_points:
            return True
        hsv_h, hsv_w = roi_hsv.shape[:2]
        scale_hx = float(hsv_w) / float(max(1, roi_w))
        flank_offset = max(
            settings.DASH_EDGE_MARGIN_PX,
            int(round(float(hsv_w) * lane_width_ratio * settings.MAT_VALIDATOR_FLANK_RATIO)),
        )
        half_patch = max(2, flank_offset // 2)
        h_samples: List[np.ndarray] = []
        s_samples: List[np.ndarray] = []
        v_samples: List[np.ndarray] = []

        for wx, wy in work_points[: settings.DASH_PRIMARY_NEAR_COUNT]:
            iy = int(round(wy * scale_hx))
            y0 = max(0, iy - half_patch)
            y1 = min(hsv_h, iy + half_patch + 1)
            if y1 <= y0:
                continue
            for sign in (-1, 1):
                cx = int(round(wx * scale_hx)) + sign * flank_offset
                x0 = max(0, cx - half_patch)
                x1 = min(hsv_w, cx + half_patch + 1)
                if x1 <= x0:
                    continue
                patch = roi_hsv[y0:y1, x0:x1]
                h_samples.append(patch[:, :, 0].ravel())
                s_samples.append(patch[:, :, 1].ravel())
                v_samples.append(patch[:, :, 2].ravel())

        if not v_samples:
            return True
        h_all = np.concatenate(h_samples)
        s_all = np.concatenate(s_samples)
        v_all = np.concatenate(v_samples)
        if v_all.size < settings.MAT_VALIDATOR_MIN_SAMPLES:
            return True

        if polarity == settings.POLARITY_DARK_ON_LIGHT:
            v_counts = np.bincount(v_all)
            v_cdf = np.cumsum(v_counts)
            p90_idx = max(
                1,
                int(round((settings.MAT_VALIDATOR_LIGHT_P90_PERCENTILE / settings.PERCENT_SCALE) * float(v_cdf[-1]))),
            )
            local_p90_v = float(np.searchsorted(v_cdf, p90_idx))
            min_v = settings.MAT_VALIDATOR_LIGHT_V_RATIO * max(1.0, local_p90_v)
            is_warm_floor = (
                (h_all >= settings.MAT_VALIDATOR_WARM_HUE_MIN)
                & (h_all <= settings.MAT_VALIDATOR_WARM_HUE_MAX)
                & (s_all >= settings.MAT_VALIDATOR_WARM_SAT_MIN)
            )
            valid_mat = (v_all >= min_v) & (~is_warm_floor)
        else:
            valid_mat = (v_all <= settings.MAT_VALIDATOR_DARK_V_MAX) & (
                s_all <= settings.MAT_VALIDATOR_DARK_SAT_MAX
            )
        return (float(np.count_nonzero(valid_mat)) / float(valid_mat.size)) >= settings.MAT_VALIDATOR_MIN_NEUTRAL_FRACTION

    def _reconstruct_from_dual_borders(
        self,
        pre: PreprocessOutput,
        boundary: Optional[RoadBoundaryObservation],
        frame_width: int,
        cal_center_full: float,
        effective_lane_ratio: float,
        rejected_borders: List[np.ndarray],
    ) -> Optional[LaneTrackingResult]:
        """Reconstruct lane centerline midpoint when bottom dashes are occluded but both solid borders are visible.

        input: pre (PreprocessOutput), boundary (Optional[RoadBoundaryObservation]), frame_width (int), cal_center_full (float), effective_lane_ratio (float), rejected_borders (List[np.ndarray])
        output: reconstructed LaneTrackingResult with center_points and reconstructed_from_borders=True, or None if unavailable
        """
        if boundary is None or not boundary.boundary_visible:
            return None
        left_pts = boundary.left_border_points
        right_pts = boundary.right_border_points
        if (
            len(left_pts) < settings.MIN_POINTS_FOR_SLOPE
            or len(right_pts) < settings.MIN_POINTS_FOR_SLOPE
        ):
            return None
        # Strict anti-hallucination gate: dual-border reconstruction may ONLY fire when both borders
        # genuinely straddle the car's nose with clear road ahead (NEVER in an empty side gap or hairpin wall!)
        if (
            boundary.left_border_x_norm is None
            or boundary.right_border_x_norm is None
            or boundary.left_border_x_norm > -settings.DASH_BORDER_RECON_STRADDLE_MIN_NORM
            or boundary.right_border_x_norm < settings.DASH_BORDER_RECON_STRADDLE_MIN_NORM
            or boundary.front_wall_distance_norm < settings.DASH_BORDER_RECON_MIN_FRONT_WALL_DIST
        ):
            return None

        # Sort both borders bottom-to-top (descending y) and sample shared vertical overlap
        l_sorted = sorted(left_pts, key=lambda pt: pt[1])
        r_sorted = sorted(right_pts, key=lambda pt: pt[1])
        y_min = max(l_sorted[0][1], r_sorted[0][1])
        y_max = min(l_sorted[-1][1], r_sorted[-1][1])
        if y_max <= y_min + settings.MIN_RUN_WIDTH_PX:
            return None

        roi_h_full = max(1, pre.roi_y_end - pre.roi_y_start)
        near_y_min = float(pre.roi_y_start) + float(roi_h_full) * (
            1.0 - settings.DASH_BORDER_RECON_MIN_Y_RATIO
        )
        if float(y_max) < near_y_min:
            return None

        l_ys = np.array([pt[1] for pt in l_sorted], dtype=np.float32)
        l_xs = np.array([pt[0] for pt in l_sorted], dtype=np.float32)
        r_ys = np.array([pt[1] for pt in r_sorted], dtype=np.float32)
        r_xs = np.array([pt[0] for pt in r_sorted], dtype=np.float32)

        sample_ys = np.linspace(float(y_max), float(y_min), settings.BOTTOM_ZONE_STRIP_COUNT + 2)
        mid_points: List[Tuple[int, int]] = []
        work_points: List[Tuple[float, float]] = []
        for yv in sample_ys:
            lx = float(np.interp(yv, l_ys, l_xs))
            rx = float(np.interp(yv, r_ys, r_xs))
            width_ratio = (rx - lx) / float(max(1, frame_width))
            if not (settings.DASH_BORDER_RECON_MIN_WIDTH_RATIO <= width_ratio <= settings.MAX_LANE_WIDTH_RATIO):
                continue
            mx = 0.5 * (lx + rx)
            if abs(mx - cal_center_full) > (
                float(frame_width) * settings.DASH_BORDER_RECON_MAX_MID_OFFSET_RATIO
            ):
                continue
            mid_points.append((int(round(mx)), int(round(yv))))
            work_points.append(
                (
                    mx / max(settings.EPSILON_SAFE_DIV, pre.scale_x),
                    (yv - float(pre.roi_y_start)) / max(settings.EPSILON_SAFE_DIV, pre.scale_y),
                )
            )

        if len(mid_points) < settings.MIN_POINTS_FOR_SLOPE:
            return None

        roi_w = pre.marking_mask.shape[1]
        if not self._validate_mat_surface(
            roi_hsv=pre.roi_hsv,
            polarity=pre.detected_polarity,
            work_points=work_points,
            roi_w=roi_w,
            lane_width_ratio=effective_lane_ratio,
        ):
            return None

        self._blind_frames = 0
        self._last_center_points = mid_points
        anchor_x = float(mid_points[0][0])
        self._last_anchor_full = (anchor_x, float(mid_points[0][1]))
        norm_span = max(
            settings.MIN_RECONSTRUCTED_HALF_WIDTH_PX,
            float(frame_width) * settings.DASH_BORDER_PROXIMITY_NORM_RATIO,
        )
        near_border_proximity = float(
            min(settings.MAX_BORDER_PROXIMITY_METRIC, abs(anchor_x - cal_center_full) / norm_span)
        )
        if abs(anchor_x - cal_center_full) > settings.MIN_RECONSTRUCTED_HALF_WIDTH_PX:
            self._last_known_lane_side = 1.0 if anchor_x > cal_center_full else -1.0

        return LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=settings.DASH_BORDER_RECON_CONFIDENCE,
            center_points=mid_points,
            left_boundary=list(left_pts),
            right_boundary=list(right_pts),
            dashed_points=[],
            observations=[],
            near_border_proximity=near_border_proximity,
            last_known_lane_side=self._last_known_lane_side,
            rejected_border_contours=rejected_borders,
            near_dashed_valid=False,
            reconstructed_from_borders=True,
        )

    @staticmethod
    def _build_solid_border_mask(
        marking_mask: np.ndarray,
        active_top_y: int,
        active_h: int,
        roi_w: int,
    ) -> np.ndarray:
        """Build a boolean working-ROI mask of rejected solid road borders to block cross-border jumps.

        input: marking_mask (np.ndarray), active_top_y (int), active_h (int), roi_w (int)
        output: boolean ndarray of shape (roi_h, roi_w) marking solid outer borders
        """
        roi_h = marking_mask.shape[0]
        solid_bool = np.zeros((roi_h, roi_w), dtype=bool)
        active_markings = marking_mask[active_top_y:roi_h, 0:roi_w]
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            active_markings,
            connectivity=settings.CONNECTED_COMPONENTS_CONNECTIVITY,
        )
        if num_labels <= 1:
            return solid_bool

        roi_area = float(max(1, roi_w * active_h))
        w_scale = max(1.0, float(roi_w) / settings.VISION_REF_WIDTH_PX)
        min_border_area = int(round(float(settings.DASH_MIN_AREA_PX) * w_scale * w_scale))
        solid_ids: List[int] = []
        for cid in range(1, num_labels):
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_border_area:
                continue
            w_ratio = float(bw) / float(max(1, roi_w))
            h_ratio = float(bh) / float(max(1, active_h))
            area_ratio = float(area) / roi_area
            approx_perim_ratio = (2.0 * float(bw + bh)) / float(max(1, roi_w))
            if (
                w_ratio > settings.DASH_MAX_WIDTH_RATIO
                or h_ratio > settings.DASH_MAX_HEIGHT_RATIO
                or area_ratio > settings.DASH_MAX_AREA_RATIO
                or approx_perim_ratio > settings.DASH_MAX_PERIMETER_RATIO
            ):
                solid_ids.append(cid)

        if solid_ids:
            solid_lut = np.zeros(num_labels, dtype=bool)
            solid_lut[solid_ids] = True
            solid_bool[active_top_y:roi_h, 0:roi_w] = solid_lut[labels]
        return solid_bool

    @staticmethod
    def _extract_rejected_border_contours(
        marking_mask: np.ndarray,
        active_top_y: int,
        active_h: int,
        roi_w: int,
        roi_y_start: int,
        scale_x: float,
        scale_y: float,
    ) -> List[np.ndarray]:
        """Extract solid-line and mat-edge contours rejected by the dash filter for debug visualization.

        input: marking_mask (np.ndarray), active_top_y (int), active_h (int), roi_w (int), roi_y_start (int), scale_x (float), scale_y (float)
        output: list of rejected border contour arrays in full-frame pixel coordinates
        """
        roi_h = marking_mask.shape[0]
        active_full = marking_mask[active_top_y:roi_h, 0:roi_w]
        stride = (
            settings.VISION_DEBUG_STRIDE
            if roi_w > int(settings.VISION_REF_WIDTH_PX)
            else 1
        )
        active_markings = active_full[::stride, ::stride] if stride > 1 else active_full
        sub_h, sub_w = active_markings.shape[:2]
        eff_scale_x = float(scale_x) * (float(roi_w) / float(max(1, sub_w)))
        eff_scale_y = float(scale_y) * (float(active_h) / float(max(1, sub_h)))
        contours, _ = cv2.findContours(
            active_markings,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        roi_area = float(max(1, sub_w * sub_h))
        rejected: List[np.ndarray] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < float(settings.DASH_MIN_AREA_PX):
                continue
            _, _, bw, bh = cv2.boundingRect(cnt)
            w_r = float(bw) / float(max(1, sub_w))
            h_r = float(bh) / float(max(1, sub_h))
            area_r = area / roi_area
            perim_r = float(cv2.arcLength(cnt, True)) / float(max(1, sub_w))
            if (
                w_r > settings.DASH_MAX_WIDTH_RATIO
                or h_r > settings.DASH_MAX_HEIGHT_RATIO
                or area_r > settings.DASH_MAX_AREA_RATIO
                or perim_r > settings.DASH_MAX_PERIMETER_RATIO
            ):
                pts = cnt.astype(np.float32).reshape((-1, 2))
                pts[:, 0] = pts[:, 0] * eff_scale_x
                pts[:, 1] = float(roi_y_start) + float(active_top_y) * float(scale_y) + pts[:, 1] * eff_scale_y
                rejected.append(np.round(pts).astype(np.int32).reshape((-1, 1, 2)))
        return rejected

    @staticmethod
    def _verify_dash_periodicity(
        chain: List[DashBlob],
        frame_width: int,
        frame_height: int,
        roi_y_start: int,
        scale_x: float,
        scale_y: float,
        camera_center_offset_pct: float,
        chassis_profile: Optional[ChassisKinematicsProfile] = None,
    ) -> List[DashBlob]:
        """Validate consecutive dash spacing in the projected ground plane to reject loop jumps.

        input: chain (List[DashBlob]), frame_width (int), frame_height (int), roi_y_start (int), scale_x (float), scale_y (float), camera_center_offset_pct (float), chassis_profile (Optional[ChassisKinematicsProfile])
        output: periodicity-verified prefix of chained DashBlob objects
        """
        if len(chain) < settings.MIN_POINTS_FOR_SLOPE:
            return chain

        active_chassis = (
            chassis_profile if chassis_profile is not None else settings.SIM_CHASSIS_PROFILE
        )
        projector = GroundPlaneProjector(
            frame_width=frame_width,
            frame_height=max(roi_y_start + 2, frame_height),
            roi_y_start=roi_y_start,
            camera_center_offset_pct=camera_center_offset_pct,
            chassis_profile=active_chassis,
        )
        scale_ratio = active_chassis.camera_height_m / max(
            settings.EPSILON_SAFE_DIV, settings.SIM_CAMERA_HEIGHT_M
        )
        min_gap_m = settings.DASH_PERIODICITY_MIN_GAP_M * scale_ratio
        max_gap_m = settings.DASH_PERIODICITY_MAX_GAP_M * scale_ratio
        full_pts = [
            (blob.cx * scale_x, float(roi_y_start) + blob.cy * scale_y)
            for blob in chain
        ]
        ground_pts = projector.project_points(full_pts)

        verified: List[DashBlob] = [chain[0]]
        accepted_gaps: List[float] = []
        for idx in range(1, len(chain)):
            x0, z0 = ground_pts[idx - 1]
            x1, z1 = ground_pts[idx]
            gap_m = math.hypot(x1 - x0, z1 - z0)
            if gap_m < min_gap_m or gap_m > max_gap_m:
                break
            if accepted_gaps:
                med_gap = float(np.median(accepted_gaps))
                if gap_m > max(min_gap_m, med_gap * settings.DASH_PERIODICITY_MAX_RATIO):
                    break
            accepted_gaps.append(gap_m)
            verified.append(chain[idx])
        return verified

    @classmethod
    def _chain_dashes_bottom_up(
        cls,
        blobs: List[DashBlob],
        cal_center_work: float,
        prev_anchor_work: Optional[Tuple[float, float]],
        roi_h: int,
        roi_w: int,
        active_top_y: int,
        road_bool: Optional[np.ndarray] = None,
        solid_border_bool: Optional[np.ndarray] = None,
        prev_slope_rad: Optional[float] = None,
        prior_x_work: Optional[float] = None,
    ) -> List[DashBlob]:
        """Select the closest active-lane anchor dash P_0 using temporal prior penalty and chain upward.

        input: blobs (List[DashBlob]), cal_center_work (float), prev_anchor_work (Optional[Tuple[float, float]]), roi_h (int), roi_w (int), active_top_y (int), road_bool (Optional[np.ndarray]), solid_border_bool (Optional[np.ndarray]), prev_slope_rad (Optional[float]), prior_x_work (Optional[float])
        output: ordered bottom-to-top list of chained center DashBlob objects
        """
        if not blobs:
            return []

        w_scale = max(1.0, float(roi_w) / settings.VISION_REF_WIDTH_PX)
        max_temp_jump = float(roi_w) * settings.DASH_ANCHOR_TEMPORAL_MAX_JUMP_RATIO
        scaled_chain_bonus = settings.DASH_ANCHOR_CHAIN_BONUS_PX * w_scale
        best_chain: List[DashBlob] = []
        best_score = float("inf")

        for start_idx, start_blob in enumerate(blobs):
            chain = cls._grow_chain_from_anchor(
                blobs=blobs,
                start_idx=start_idx,
                roi_h=roi_h,
                roi_w=roi_w,
                active_top_y=active_top_y,
                road_bool=road_bool,
                solid_border_bool=solid_border_bool,
                prev_slope_rad=prev_slope_rad,
            )

            # Anchor preference: close to bottom + near camera center / previous anchor / temporal prior
            dist_from_bottom = max(0.0, float(roi_h) - start_blob.cy)
            dist_from_center = abs(start_blob.cx - cal_center_work)

            if prev_anchor_work is not None:
                temp_dist = math.hypot(
                    start_blob.cx - prev_anchor_work[0],
                    start_blob.cy - prev_anchor_work[1],
                )
                if temp_dist <= max_temp_jump:
                    anchor_cost = (
                        settings.DASH_ANCHOR_TEMPORAL_WEIGHT * temp_dist
                        + settings.DASH_ANCHOR_MAX_Y_PENALTY * dist_from_bottom
                    )
                else:
                    anchor_cost = (
                        dist_from_center
                        + settings.DASH_ANCHOR_MAX_Y_PENALTY * dist_from_bottom
                        + scaled_chain_bonus
                    )
            else:
                anchor_cost = (
                    dist_from_center
                    + settings.DASH_ANCHOR_MAX_Y_PENALTY * dist_from_bottom
                )

            if prior_x_work is not None:
                anchor_cost += settings.DASH_PRIOR_SPATIAL_PENALTY_WEIGHT * abs(
                    start_blob.cx - prior_x_work
                )

            # Reward anchors that form a verified multi-dash chain over isolated dots
            chain_bonus = scaled_chain_bonus * float(
                min(settings.WIDTH_LEARNING_STRIP_LIMIT, len(chain) - 1)
            )
            total_score = anchor_cost - chain_bonus

            if total_score < best_score:
                best_score = total_score
                best_chain = chain

        return best_chain

    @staticmethod
    def _grow_chain_from_anchor(
        blobs: List[DashBlob],
        start_idx: int,
        roi_h: int,
        roi_w: int,
        active_top_y: int,
        road_bool: Optional[np.ndarray] = None,
        solid_border_bool: Optional[np.ndarray] = None,
        prev_slope_rad: Optional[float] = None,
    ) -> List[DashBlob]:
        """Grow one greedy bottom-up nearest-neighbor chain starting at blobs[start_idx].

        input: blobs (List[DashBlob]), start_idx (int), roi_h (int), roi_w (int), active_top_y (int), road_bool (Optional[np.ndarray]), solid_border_bool (Optional[np.ndarray]), prev_slope_rad (Optional[float])
        output: bottom-to-top list of sequentially chained DashBlob objects
        """
        chain: List[DashBlob] = [blobs[start_idx]]
        used: set[int] = {start_idx}
        prev_angle_rad: Optional[float] = None
        expected_first_rad = (
            settings.DASH_CHAIN_PREV_SLOPE_PRIOR_WEIGHT * prev_slope_rad
            if prev_slope_rad is not None
            else 0.0
        )
        first_max_rad = math.radians(settings.DASH_CHAIN_FIRST_MAX_ANGLE_DEG)
        curve_first_abs_max_rad = math.radians(settings.DASH_CHAIN_CURVE_FIRST_MAX_ANGLE_DEG)
        turn_max_rad = math.radians(settings.DASH_CHAIN_MAX_TURN_DELTA_DEG)
        min_vert_rad = math.radians(settings.DASH_MIN_VERTICAL_ANGLE_DEG)
        w_scale = max(1.0, float(roi_w) / settings.VISION_REF_WIDTH_PX)
        min_dy_px = settings.DASH_CHAIN_MIN_DY_PX * w_scale
        bottom_clip_margin = settings.DASH_CHAIN_BOTTOM_CLIP_MARGIN_PX * w_scale
        active_span = float(max(1, roi_h - active_top_y))
        max_dx_px = float(roi_w) * settings.DASH_MAX_DX_STEP_RATIO
        n_bridge = max(1, settings.DASH_ROAD_BRIDGE_SAMPLES)
        bridge_step = (
            (settings.DASH_BRIDGE_T_MAX - settings.DASH_BRIDGE_T_MIN) / float(max(1, n_bridge - 1))
            if n_bridge > 1
            else 0.0
        )
        bridge_t: Tuple[float, ...] = tuple(
            settings.DASH_BRIDGE_T_MIN + bridge_step * float(i) for i in range(n_bridge)
        )
        min_road_hits = int(
            math.ceil(
                settings.DASH_ROAD_BRIDGE_MIN_RATIO * float(n_bridge) - settings.EPSILON_SAFE_DIV
            )
        )
        max_x = max(0, roi_w - 1)
        max_y = max(0, roi_h - 1)

        while True:
            curr = chain[-1]
            # Perspective-scaled max step radius: wider near bottom, tighter near horizon
            y_frac = max(0.0, min(1.0, (curr.cy - float(active_top_y)) / active_span))
            step_ratio = (
                settings.DASH_CHAIN_TOP_MAX_STEP_RATIO * (1.0 - y_frac)
                + settings.DASH_CHAIN_BOTTOM_MAX_STEP_RATIO * y_frac
            )
            max_step_px = float(roi_w) * step_ratio

            best_idx: Optional[int] = None
            best_cost = float("inf")
            best_angle = 0.0

            for idx, cand in enumerate(blobs):
                if idx in used:
                    continue
                dy = curr.cy - cand.cy
                if dy < min_dy_px:
                    continue
                dx = cand.cx - curr.cx
                if abs(dx) > max_dx_px:
                    continue
                # Reject flat horizontal jumps across lanes or border strokes
                if math.atan2(dy, max(settings.EPSILON_SAFE_DIV, abs(dx))) < min_vert_rad:
                    continue
                dist = math.hypot(dx, dy)
                if dist > max_step_px:
                    continue

                # Perspective area gate: only reject sudden ballooning when curr is not bottom-clipped
                curr_is_complete = curr.cy < (float(roi_h) - bottom_clip_margin)
                if curr_is_complete and cand.area > (curr.area * settings.DASH_CHAIN_MAX_AREA_GROWTH):
                    continue

                seg_angle = math.atan2(dx, dy)
                if prev_angle_rad is None:
                    angle_diff = abs(seg_angle - expected_first_rad)
                    if angle_diff > first_max_rad or abs(seg_angle) > curve_first_abs_max_rad:
                        continue
                else:
                    angle_diff = abs(seg_angle - prev_angle_rad)
                    # Allow sharper corner-entry chaining in mid/upper ROI when road surface bridges cleanly
                    in_upper_curve = cand.cy <= (float(roi_h) * settings.DASH_CHAIN_UPPER_CURVE_Y_RATIO)
                    allowed_turn_rad = (
                        math.radians(settings.DASH_CHAIN_CURVE_MAX_TURN_DELTA_DEG)
                        if in_upper_curve
                        else turn_max_rad
                    )
                    if angle_diff > allowed_turn_rad:
                        continue

                if road_bool is not None or solid_border_bool is not None:
                    blocked = False
                    road_hits = 0
                    for t_val in bridge_t:
                        sx = int(round(curr.cx + t_val * dx))
                        sy = int(round(curr.cy - t_val * dy))
                        if sx < 0:
                            sx = 0
                        elif sx > max_x:
                            sx = max_x
                        if sy < 0:
                            sy = 0
                        elif sy > max_y:
                            sy = max_y
                        if solid_border_bool is not None and solid_border_bool[sy, sx]:
                            blocked = True
                            break
                        if road_bool is not None and road_bool[sy, sx]:
                            road_hits += 1
                    if blocked:
                        continue
                    if road_bool is not None and road_hits < min_road_hits:
                        continue

                # Penalize tiny stray specks compared to consistent-sized dashes
                area_ratio = min(curr.area, cand.area) / max(1.0, max(curr.area, cand.area))
                size_penalty = settings.DASH_CHAIN_SIZE_PENALTY_WEIGHT * (1.0 - area_ratio)
                cost = dist * (
                    1.0
                    + settings.DASH_CHAIN_ANGLE_COST_WEIGHT * angle_diff
                    + size_penalty
                )
                if cost < best_cost:
                    best_cost = cost
                    best_idx = idx
                    best_angle = seg_angle

            if best_idx is None:
                break

            used.add(best_idx)
            chain.append(blobs[best_idx])
            prev_angle_rad = best_angle

        return chain

    def _build_turn_memory_fallback(self, frame_width: int) -> LaneTrackingResult:
        """Hold last committed lane geometry unchanged during momentary dash occlusion without straightening wheels.

        input: frame_width (int) full camera frame width in pixels
        output: LaneTrackingResult holding committed trajectory with detected=False and using_turn_memory=True
        """
        _ = frame_width
        self._blind_frames += 1
        if (
            self._last_center_points
            and self._blind_frames <= settings.MAX_BLIND_FRAMES_MEMORY
        ):
            decay = settings.TURN_MEMORY_DECAY ** self._blind_frames
            return LaneTrackingResult(
                detected=False,
                using_turn_memory=True,
                confidence=float(settings.TURN_MEMORY_BASE_CONFIDENCE * decay),
                center_points=list(self._last_center_points),
                left_boundary=[],
                right_boundary=[],
                dashed_points=[],
                observations=[],
                near_border_proximity=0.0,
                last_known_lane_side=self._last_known_lane_side,
            )

        self._last_anchor_full = None
        self._last_center_points = []
        self._last_chain_len = 0
        return LaneTrackingResult(
            detected=False,
            using_turn_memory=False,
            confidence=0.0,
            center_points=[],
            left_boundary=[],
            right_boundary=[],
            dashed_points=[],
            observations=[],
            near_border_proximity=0.0,
            last_known_lane_side=self._last_known_lane_side,
        )

    @staticmethod
    def _interpolate_border_x_at_y(
        border_points: List[Tuple[int, int]],
        target_y: float,
    ) -> Optional[float]:
        """Interpolate a tracked solid border polyline's x coordinate at a given full-frame row y.

        input: border_points (List[Tuple[int, int]]), target_y (float)
        output: interpolated full-frame x coordinate float, or None when target_y is outside border vertical span
        """
        if len(border_points) < settings.MIN_POINTS_FOR_SLOPE:
            return None
        ys = [float(pt[1]) for pt in border_points]
        min_y = min(ys)
        max_y = max(ys)
        if target_y < min_y or target_y > max_y:
            return None
        best_x: Optional[float] = None
        best_dist = float("inf")
        for idx in range(len(border_points) - 1):
            x0, y0 = float(border_points[idx][0]), float(border_points[idx][1])
            x1, y1 = float(border_points[idx + 1][0]), float(border_points[idx + 1][1])
            lo_y, hi_y = (y0, y1) if y0 <= y1 else (y1, y0)
            if lo_y <= target_y <= hi_y:
                dy = y1 - y0
                if abs(dy) <= settings.EPSILON_SAFE_DIV:
                    return 0.5 * (x0 + x1)
                frac = (target_y - y0) / dy
                return x0 + frac * (x1 - x0)
            dist = min(abs(target_y - y0), abs(target_y - y1))
            if dist < best_dist:
                best_dist = dist
                best_x = x0 if abs(target_y - y0) <= abs(target_y - y1) else x1
        return best_x

    @classmethod
    def _filter_blobs_inside_corridor(
        cls,
        blobs: List[DashBlob],
        boundary: Optional[RoadBoundaryObservation],
        roi_y_start: int,
        scale_x: float,
        scale_y: float,
        prior_x_work: Optional[float],
        roi_w: int,
    ) -> List[DashBlob]:
        """Reject any candidate dash blob outside tracked left/right solid borders or corridor lateral limits.

        input: blobs (List[DashBlob]), boundary (Optional[RoadBoundaryObservation]), roi_y_start (int), scale_x (float), scale_y (float), prior_x_work (Optional[float]), roi_w (int)
        output: filtered list of DashBlob instances strictly inside the drivable road corridor
        """
        if not blobs:
            return []
        left_pts = (
            boundary.left_border_points
            if (
                boundary is not None
                and boundary.left_border_x_norm is not None
                and boundary.left_border_x_norm < 0.0
            )
            else []
        )
        right_pts = (
            boundary.right_border_points
            if (
                boundary is not None
                and boundary.right_border_x_norm is not None
                and boundary.right_border_x_norm > 0.0
            )
            else []
        )
        clearance_full = settings.DASH_BORDER_INNER_CLEARANCE_PX * max(1.0, scale_x)
        wall_excl_full = settings.DASH_SOLID_WALL_EXCLUSION_PX * max(1.0, scale_x)
        wall_ext_full = settings.DASH_WALL_ENDPOINT_EXTEND_PX * max(1.0, scale_x)
        max_prior_dx = float(roi_w) * settings.DASH_MAX_CORRIDOR_LATERAL_OFFSET_RATIO
        guardrails = boundary.guardrail_polylines if (boundary is not None and boundary.boundary_visible) else []
        guardrail_boxes: List[Tuple[float, float, float, float, List[Tuple[int, int]]]] = []
        if guardrails:
            box_pad = wall_excl_full + wall_ext_full
            for poly in guardrails:
                if len(poly) < settings.MIN_POINTS_FOR_SLOPE:
                    continue
                xs = [float(pt[0]) for pt in poly]
                ys = [float(pt[1]) for pt in poly]
                guardrail_boxes.append(
                    (min(xs) - box_pad, max(xs) + box_pad, min(ys) - box_pad, max(ys) + box_pad, poly)
                )

        kept: List[DashBlob] = []
        for blob in blobs:
            full_x = blob.cx * scale_x
            full_y = float(roi_y_start) + blob.cy * scale_y
            # Reject glare-split border fragments sitting on or immediately off the tangent end of a solid wall
            if guardrail_boxes and cls._is_near_guardrail_wall(
                px=full_x,
                py=full_y,
                guardrail_boxes=guardrail_boxes,
                excl_dist=wall_excl_full,
                extend_dist=wall_ext_full,
            ):
                continue
            lx = cls._interpolate_border_x_at_y(left_pts, full_y) if left_pts else None
            rx = cls._interpolate_border_x_at_y(right_pts, full_y) if right_pts else None
            if lx is not None and rx is not None and lx >= rx:
                lx = None
                rx = None
            if lx is not None and full_x <= (lx + clearance_full):
                continue
            if rx is not None and full_x >= (rx - clearance_full):
                continue
            if prior_x_work is not None and abs(blob.cx - prior_x_work) > max_prior_dx:
                continue
            kept.append(blob)
        return kept

    @staticmethod
    def _is_near_guardrail_wall(
        px: float,
        py: float,
        guardrail_boxes: List[Tuple[float, float, float, float, List[Tuple[int, int]]]],
        excl_dist: float,
        extend_dist: float,
    ) -> bool:
        """Return True when a candidate blob sits on or collinearly off the glare-broken end of a solid border.

        input: px (float), py (float), guardrail_boxes (List[Tuple[float, float, float, float, List[Tuple[int, int]]]]), excl_dist (float), extend_dist (float)
        output: True if point lies within excl_dist of any guardrail segment or its tangent-extended endpoints
        """
        excl_sq = excl_dist * excl_dist
        for min_x, max_x, min_y, max_y, poly in guardrail_boxes:
            if px < min_x or px > max_x or py < min_y or py > max_y:
                continue
            n_pts = len(poly)
            for idx in range(n_pts - 1):
                ax, ay = float(poly[idx][0]), float(poly[idx][1])
                bx, by = float(poly[idx + 1][0]), float(poly[idx + 1][1])
                vx, vy = bx - ax, by - ay
                seg_len_sq = vx * vx + vy * vy
                if seg_len_sq <= settings.EPSILON_SAFE_DIV:
                    continue
                seg_len = math.sqrt(seg_len_sq)
                t = ((px - ax) * vx + (py - ay) * vy) / seg_len_sq
                # Extend tangent only past the outer endpoints of the polyline to catch glare breaks
                t_min = -(extend_dist / seg_len) if idx == 0 else 0.0
                t_max = 1.0 + (extend_dist / seg_len) if idx == (n_pts - 2) else 1.0
                t_clamped = max(t_min, min(t_max, t))
                dx = px - (ax + t_clamped * vx)
                dy = py - (ay + t_clamped * vy)
                if (dx * dx + dy * dy) <= excl_sq:
                    return True
        return False


PureDashedLineTracker = BottomUpLaneTracker
