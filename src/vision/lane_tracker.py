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
from src.vision.ground_plane import GroundPlaneProjector
from src.vision.models import LaneTrackingResult, PreprocessOutput, StripObservation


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
    ) -> LaneTrackingResult:
        """Detect unoccluded Near-PID center dashes inside drivable_corridor_mask and chain bottom-up.

        input: pre (PreprocessOutput), frame_width (int), camera_center_offset_pct (float), drivable_corridor_mask (Optional[np.ndarray])
        output: LaneTrackingResult with chained center dashes strictly gated by opaque wall mask and Near-PID zone
        """
        marking_mask = pre.marking_mask
        road_mask = pre.road_mask
        roi_h, roi_w = marking_mask.shape[:2]
        scale_x = pre.scale_x
        scale_y = pre.scale_y

        active_top_y = int(round(float(roi_h) * settings.FAR_FIELD_IGNORE_TOP_RATIO))
        active_h = max(1, roi_h - active_top_y)

        rejected_borders = self._extract_rejected_border_contours(
            marking_mask=marking_mask,
            active_top_y=active_top_y,
            active_h=active_h,
            roi_w=roi_w,
            roi_y_start=pre.roi_y_start,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        # Apply opaque solid-border occlusion mask strictly BEFORE dash extraction
        if drivable_corridor_mask is not None and drivable_corridor_mask.shape[:2] == marking_mask.shape[:2]:
            dash_source_mask = cv2.bitwise_and(marking_mask, drivable_corridor_mask)
        else:
            dash_source_mask = marking_mask

        dash_blobs = self._extract_dash_blobs(
            marking_mask=dash_source_mask,
            road_mask=road_mask,
            active_top_y=active_top_y,
            active_h=active_h,
            roi_w=roi_w,
            roi_gray=pre.roi_gray,
            road_luma=pre.road_luminance,
            polarity=pre.detected_polarity,
        )
        if not dash_blobs:
            fallback = self._build_turn_memory_fallback(frame_width)
            fallback.rejected_border_contours = rejected_borders
            return fallback

        solid_border_bool = self._build_solid_border_mask(
            marking_mask=marking_mask,
            active_top_y=active_top_y,
            active_h=active_h,
            roi_w=roi_w,
        )
        road_bool = road_mask > 0

        center_frac = 0.5 + (camera_center_offset_pct / settings.PERCENT_SCALE)
        cal_center_work = float(roi_w) * float(
            np.clip(
                center_frac,
                settings.CAMERA_CENTER_FRACTION_MIN,
                settings.CAMERA_CENTER_FRACTION_MAX,
            )
        )

        prev_anchor_work: Optional[Tuple[float, float]] = None
        if self._last_anchor_full is not None:
            prev_anchor_work = (
                self._last_anchor_full[0] / max(settings.EPSILON_SAFE_DIV, scale_x),
                (self._last_anchor_full[1] - float(pre.roi_y_start))
                / max(settings.EPSILON_SAFE_DIV, scale_y),
            )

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
        )
        if not chain:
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
        )
        # Strict Near-PID Zone Gate: anchor dash MUST lie in lower NEAR_PID_ZONE_RATIO of ROI
        near_pid_y_min_work = float(roi_h) * (1.0 - settings.NEAR_PID_ZONE_RATIO)
        has_near_pid_anchor = bool(chain) and (chain[0].cy >= near_pid_y_min_work)
        min_single_confirm_area = float(
            settings.DASH_MIN_AREA_PX * settings.DASH_SOLIDITY_MIN_AREA_FACTOR
        )
        if not chain or not has_near_pid_anchor or (
            len(chain) < settings.MIN_POINTS_FOR_SLOPE
            and self._last_chain_len < settings.MIN_POINTS_FOR_SLOPE
            and chain[0].area < min_single_confirm_area
        ):
            if not has_near_pid_anchor:
                # Far-only dashes outside Near-PID zone are strictly rejected (clear chain completely)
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
    ) -> List[DashBlob]:
        """Extract genuine center-dash connected components while rejecting borders and text.

        Description:
            Applies strict perspective-aware bounding-box, area, peak local
            contrast, and Pick's-theorem convex-hull solidity limits to reject
            solid outer borders, horizontal mat boundaries, handwritten ``#2``
            text, and faint bare-floor smudges, while requiring drivable
            ``road_mask`` surface on BOTH left and right flanks.

        Args:
            marking_mask (np.ndarray): Binary marking mask (working ROI).
            road_mask (np.ndarray): Binary isolated road surface mask (working ROI).
            active_top_y (int): Top row of active near-to-mid ROI band.
            active_h (int): Height of active band in pixels.
            roi_w (int): Working width of the ROI in pixels.
            roi_gray (Optional[np.ndarray]): Optional blurred grayscale ROI for contrast check.
            road_luma (Optional[float]): Optional median road luminance for contrast check.
            polarity (Optional[str]): Optional detected polarity string.

        Returns:
            List[DashBlob]: Validated discrete dash blobs sorted bottom-to-top.
        """
        roi_h = marking_mask.shape[0]
        active_markings = marking_mask[active_top_y:roi_h, 0:roi_w]
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            active_markings,
            connectivity=settings.CONNECTED_COMPONENTS_CONNECTIVITY,
        )
        if num_labels <= 1:
            return []

        road_bool = road_mask > 0
        roi_area = float(max(1, roi_w * active_h))
        pad_in = max(1, int(round(float(roi_w) * settings.DASH_FLANK_PROBE_INNER_RATIO)))
        pad_out = max(
            pad_in + settings.DASH_EDGE_MARGIN_PX,
            int(round(float(roi_w) * settings.DASH_FLANK_PROBE_OUTER_RATIO)),
        )

        far_band_end_rel = int(round(float(active_h) * settings.FAR_ZONE_Y_END_RATIO))
        min_solidity_area = settings.DASH_MIN_AREA_PX * settings.DASH_SOLIDITY_MIN_AREA_FACTOR
        blobs: List[DashBlob] = []
        for cid in range(1, num_labels):
            bx = int(stats[cid, cv2.CC_STAT_LEFT])
            by_rel = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])

            in_far_zone = by_rel < far_band_end_rel
            min_area = settings.DASH_FAR_MIN_AREA_PX if in_far_zone else settings.DASH_MIN_AREA_PX
            min_w = settings.DASH_FAR_MIN_WIDTH_PX if in_far_zone else settings.DASH_MIN_WIDTH_PX
            min_h = settings.DASH_FAR_MIN_HEIGHT_PX if in_far_zone else settings.DASH_MIN_HEIGHT_PX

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
            if area >= min_solidity_area and np.any(comp_mask):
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
            left_road = float(np.mean(road_bool[y0:y1, lx0:lx1])) if has_left_probe else 0.0
            right_road = float(np.mean(road_bool[y0:y1, rx0:rx1])) if has_right_probe else 0.0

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
        solid_ids: List[int] = []
        for cid in range(1, num_labels):
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < settings.DASH_MIN_AREA_PX:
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
            solid_bool[active_top_y:roi_h, 0:roi_w] = np.isin(labels, solid_ids)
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
        active_markings = marking_mask[active_top_y:roi_h, 0:roi_w]
        contours, _ = cv2.findContours(
            active_markings,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        roi_area = float(max(1, roi_w * active_h))
        rejected: List[np.ndarray] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < float(settings.DASH_MIN_AREA_PX):
                continue
            _, _, bw, bh = cv2.boundingRect(cnt)
            w_r = float(bw) / float(max(1, roi_w))
            h_r = float(bh) / float(max(1, active_h))
            area_r = area / roi_area
            perim_r = float(cv2.arcLength(cnt, True)) / float(max(1, roi_w))
            if (
                w_r > settings.DASH_MAX_WIDTH_RATIO
                or h_r > settings.DASH_MAX_HEIGHT_RATIO
                or area_r > settings.DASH_MAX_AREA_RATIO
                or perim_r > settings.DASH_MAX_PERIMETER_RATIO
            ):
                pts = cnt.astype(np.float32).reshape((-1, 2))
                pts[:, 0] = pts[:, 0] * float(scale_x)
                pts[:, 1] = float(roi_y_start) + (pts[:, 1] + float(active_top_y)) * float(scale_y)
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
    ) -> List[DashBlob]:
        """Validate consecutive dash spacing in the projected ground plane to reject loop jumps.

        input: chain (List[DashBlob]), frame_width (int), frame_height (int), roi_y_start (int), scale_x (float), scale_y (float), camera_center_offset_pct (float)
        output: periodicity-verified prefix of chained DashBlob objects
        """
        if len(chain) < settings.MIN_POINTS_FOR_SLOPE:
            return chain

        projector = GroundPlaneProjector(
            frame_width=frame_width,
            frame_height=max(roi_y_start + 2, frame_height),
            roi_y_start=roi_y_start,
            camera_center_offset_pct=camera_center_offset_pct,
        )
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
            if gap_m < settings.DASH_PERIODICITY_MIN_GAP_M or gap_m > settings.DASH_PERIODICITY_MAX_GAP_M:
                break
            if accepted_gaps:
                med_gap = float(np.median(accepted_gaps))
                if gap_m > max(settings.DASH_PERIODICITY_MIN_GAP_M, med_gap * settings.DASH_PERIODICITY_MAX_RATIO):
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
    ) -> List[DashBlob]:
        """Select the closest active-lane anchor dash P_0 and chain upward dash-by-dash.

        input: blobs (List[DashBlob]), cal_center_work (float), prev_anchor_work (Optional[Tuple[float, float]]), roi_h (int), roi_w (int), active_top_y (int), road_bool (Optional[np.ndarray]), solid_border_bool (Optional[np.ndarray]), prev_slope_rad (Optional[float])
        output: ordered bottom-to-top list of chained center DashBlob objects
        """
        if not blobs:
            return []

        max_temp_jump = float(roi_w) * settings.DASH_ANCHOR_TEMPORAL_MAX_JUMP_RATIO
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

            # Anchor preference: close to bottom + near camera center (or previous anchor)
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
                        + settings.DASH_ANCHOR_CHAIN_BONUS_PX
                    )
            else:
                anchor_cost = (
                    dist_from_center
                    + settings.DASH_ANCHOR_MAX_Y_PENALTY * dist_from_bottom
                )

            # Reward anchors that form a verified multi-dash chain over isolated dots
            chain_bonus = settings.DASH_ANCHOR_CHAIN_BONUS_PX * float(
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
        turn_max_rad = math.radians(settings.DASH_CHAIN_MAX_TURN_DELTA_DEG)
        active_span = float(max(1, roi_h - active_top_y))
        max_dx_px = float(roi_w) * settings.DASH_MAX_DX_STEP_RATIO
        bridge_t = np.linspace(
            settings.DASH_BRIDGE_T_MIN,
            settings.DASH_BRIDGE_T_MAX,
            settings.DASH_ROAD_BRIDGE_SAMPLES,
        )

        while True:
            curr = chain[-1]
            # Perspective-scaled max step radius: wider near bottom, tighter near horizon
            y_frac = float(np.clip((curr.cy - float(active_top_y)) / active_span, 0.0, 1.0))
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
                if dy < settings.DASH_CHAIN_MIN_DY_PX:
                    continue
                dx = cand.cx - curr.cx
                if abs(dx) > max_dx_px:
                    continue
                dist = math.hypot(dx, dy)
                if dist > max_step_px:
                    continue

                # Perspective area gate: only reject sudden ballooning when curr is not bottom-clipped
                curr_is_complete = curr.cy < (float(roi_h) - settings.DASH_CHAIN_BOTTOM_CLIP_MARGIN_PX)
                if curr_is_complete and cand.area > (curr.area * settings.DASH_CHAIN_MAX_AREA_GROWTH):
                    continue

                seg_angle = math.atan2(dx, dy)
                if prev_angle_rad is None:
                    if abs(seg_angle) > first_max_rad:
                        continue
                    angle_diff = abs(seg_angle - expected_first_rad)
                else:
                    angle_diff = abs(seg_angle - prev_angle_rad)
                    if angle_diff > turn_max_rad:
                        continue

                if road_bool is not None or solid_border_bool is not None:
                    xs = np.clip(
                        np.round(curr.cx + bridge_t * dx).astype(np.int32),
                        0,
                        max(0, roi_w - 1),
                    )
                    ys = np.clip(
                        np.round(curr.cy - bridge_t * dy).astype(np.int32),
                        0,
                        max(0, roi_h - 1),
                    )
                    if solid_border_bool is not None and bool(np.any(solid_border_bool[ys, xs])):
                        continue
                    if (
                        road_bool is not None
                        and float(np.mean(road_bool[ys, xs])) < settings.DASH_ROAD_BRIDGE_MIN_RATIO
                    ):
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
        """Maintain brief decaying trajectory memory during momentary dash occlusion.

        Description:
            Prevents sudden zero-frame dropouts when a sharp corner momentarily
            removes dashes for up to ``MAX_BLIND_FRAMES_MEMORY`` frames, while
            never fabricating fake locks if no dashes were ever acquired (e.g.
            bare tiled floor off-track).

        Args:
            frame_width (int): Full frame width in pixels.

        Returns:
            LaneTrackingResult: Turn-memory fallback or empty SEARCH result.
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


PureDashedLineTracker = BottomUpLaneTracker
