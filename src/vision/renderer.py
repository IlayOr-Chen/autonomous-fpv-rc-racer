"""Tesla-style Autopilot Augmented Reality (AR) overlay renderer.

Description:
    Draws the semi-transparent glowing cyan drivable lane carpet, highlighted
    left/right solid lane boundaries, detected dashed center beacons,
    segment-by-segment slope vectors, bright YELLOW center trajectory line,
    lookahead target reticle, toggleable ROI horizon line, Picture-in-Picture
    CV debug mask, and real-time HUD telemetry (`Wheel`, `Speed`, `FPS`,
    `Latency`, `Polarity`, `Mode`).
"""

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import settings
from src.vision.models import VisionResult


class TeslaOverlayRenderer:
    """Renders futuristic Tesla FSD-style AR visuals onto live FPV frames.

    Description:
        Produces clear, high-contrast visual telemetry readable on both bright
        white track mats and dark asphalt track mats.
    """

    def __init__(self) -> None:
        """Initialize overlay animation phase counter.

        Description:
            Tracks a lightweight frame counter for smooth pulsing reticle effects.

        Args:
            None.

        Returns:
            None.
        """
        self._tick: int = 0

    def render(
        self,
        frame_bgr: np.ndarray,
        vision: VisionResult,
        wheel_pct: float = settings.WHEEL_PERCENT_CENTER,
        speed_pct: float = settings.SPEED_PERCENT_MIN,
        fps: float = settings.DEFAULT_VIDEO_FPS,
        mode: str = settings.MODE_AUTONOMOUS,
        show_horizon: bool = True,
        show_debug_mask: bool = True,
        drive_state: str = settings.DRIVE_STATE_NORMAL,
        corner_phase: str = settings.CORNER_PHASE_STRAIGHT,
        speed_state: str = settings.SPEED_STATE_STRAIGHT,
        upcoming_turn_label: str = "",
        turn_memory_active: bool = False,
        control_tier: str = settings.CONTROL_TIER_DASHED_TRACK,
        frame_age_ms: Optional[float] = None,
        nav_intent: str = settings.NAV_INTENT_STRAIGHT,
        nav_committed: bool = False,
        nav_confidence: float = 1.0,
    ) -> np.ndarray:
        """Draw 3D dash checkpoint spheres, guardrail walls, yellow centerline, top navigation arrow, and HUD.

        input: frame_bgr (np.ndarray), vision (VisionResult), wheel_pct (float), speed_pct (float), fps (float), mode (str), show_horizon (bool), show_debug_mask (bool), drive_state (str), corner_phase (str), speed_state (str), upcoming_turn_label (str), turn_memory_active (bool), control_tier (str), frame_age_ms (Optional[float]), nav_intent (str), nav_committed (bool), nav_confidence (float)
        output: annotated BGR image array with 3D checkpoint spheres, top navigation arrow, guardrail AR, and HUD
        """
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
            or frame_bgr.ndim not in (2, 3)
            or frame_bgr.shape[0] <= 0
            or frame_bgr.shape[1] <= 0
        ):
            raise ValueError("Input frame_bgr must be a non-empty 2D or 3D NumPy image array.")

        self._tick += 1
        canvas = self._normalize_canvas(frame_bgr)
        height, width = canvas.shape[:2]

        safe_wheel = self._sanitize_metric(
            wheel_pct,
            default=settings.WHEEL_PERCENT_CENTER,
            min_val=settings.WHEEL_PERCENT_MIN,
            max_val=settings.WHEEL_PERCENT_MAX,
        )
        safe_speed = self._sanitize_metric(
            speed_pct,
            default=settings.SPEED_PERCENT_MIN,
            min_val=settings.SPEED_PERCENT_MIN,
            max_val=settings.SPEED_PERCENT_MAX,
        )
        safe_fps = self._sanitize_metric(fps, default=0.0, min_val=0.0)
        safe_nav_conf = self._sanitize_metric(
            nav_confidence,
            default=0.0,
            min_val=0.0,
            max_val=1.0,
        )
        safe_age_ms: Optional[float] = None
        if frame_age_ms is not None:
            try:
                parsed_age = float(frame_age_ms)
                if math.isfinite(parsed_age):
                    safe_age_ms = max(0.0, parsed_age)
            except (TypeError, ValueError):
                safe_age_ms = None

        if show_horizon:
            self._draw_horizon_line(canvas, vision.roi_y_start, width)
            self._draw_zone_dividers(canvas, vision, width)

        tracking = vision.tracking
        # Render secondary solid road boundary lightly as a distinct guardrail wall indicator
        if vision.boundary_visible and vision.boundary.guardrail_polylines:
            self._draw_boundary_guardrails(canvas, vision.boundary.guardrail_polylines)

        # Show raw rejected solid-border contours ONLY in subtle dim gray when CV Debug Mask is enabled
        if show_debug_mask and tracking.rejected_border_contours:
            cv2.drawContours(
                canvas,
                tracking.rejected_border_contours,
                -1,
                settings.COLOR_REJECTED_BORDER_BGR,
                1,
                cv2.LINE_AA,
            )

        # Draw bright YELLOW trajectory strictly when real dashes or verified centered road tracking exist
        # (never paint a misleading stale yellow trajectory across empty floor during blind dropouts!)
        has_real_dashes = len(tracking.dashed_points) >= 1
        has_valid_centerline = (
            tracking.detected
            and not tracking.reconstructed_from_borders
            and len(tracking.center_points) >= settings.MIN_POINTS_FOR_SLOPE
        )
        if has_valid_centerline:
            self._draw_yellow_center_line(canvas, tracking.center_points)
            self._draw_slope_vectors(canvas, vision)
            self._draw_zone_targets(canvas, vision)
            self._draw_target_reticle(canvas, vision.slope.target_point)
        if has_real_dashes:
            self._draw_checkpoint_circles(
                canvas=canvas,
                dashed_points=tracking.dashed_points,
                roi_y_start=vision.roi_y_start,
                frame_height=height,
            )

        if show_debug_mask and vision.debug_mask is not None and vision.debug_mask.size > 0:
            self._draw_debug_pip(canvas, vision.debug_mask, width, height)

        self._draw_top_navigation_arrow(
            canvas=canvas,
            nav_intent=nav_intent,
            nav_committed=nav_committed,
            nav_confidence=safe_nav_conf,
            upcoming_turn_label=upcoming_turn_label,
        )
        self._draw_hud_panel(
            canvas=canvas,
            vision=vision,
            wheel_pct=safe_wheel,
            speed_pct=safe_speed,
            fps=safe_fps,
            mode=mode,
            drive_state=drive_state,
            corner_phase=corner_phase,
            speed_state=speed_state,
            upcoming_turn_label=upcoming_turn_label,
            turn_memory_active=turn_memory_active,
            control_tier=control_tier,
            frame_age_ms=safe_age_ms,
        )
        return canvas

    @staticmethod
    def _sanitize_metric(
        value: float,
        default: float,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
    ) -> float:
        """Sanitize numeric HUD metrics against NaN/Inf and enforce optional bounds.

        input: value (float), default (float), min_val (Optional[float]), max_val (Optional[float])
        output: finite clamped float metric suitable for HUD rendering
        """
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return float(default)
        if not math.isfinite(numeric):
            numeric = float(default)
        if min_val is not None:
            numeric = max(float(min_val), numeric)
        if max_val is not None:
            numeric = min(float(max_val), numeric)
        return numeric

    @staticmethod
    def _normalize_canvas(frame_bgr: np.ndarray) -> np.ndarray:
        """Convert a valid 2D/3D frame into a writable 3-channel uint8 BGR canvas.

        input: frame_bgr (np.ndarray) source frame
        output: writable 3-channel uint8 BGR copy
        """
        src = frame_bgr
        if src.dtype != np.uint8:
            clean = np.nan_to_num(
                src,
                nan=0.0,
                posinf=float(settings.BINARY_MASK_MAX_VAL),
                neginf=0.0,
            )
            src = np.clip(clean, 0.0, float(settings.BINARY_MASK_MAX_VAL)).astype(np.uint8)
        if src.ndim == 2:
            return cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
        if src.shape[2] > settings.BGR_CHANNEL_COUNT:
            return src[:, :, : settings.BGR_CHANNEL_COUNT].copy()
        return src.copy()

    @staticmethod
    def _draw_boundary_guardrails(
        canvas: np.ndarray,
        guardrail_polylines: List[List[Tuple[int, int]]],
    ) -> None:
        """Render detected solid outer road borders lightly as distinct guardrail wall indicators.

        input: canvas (np.ndarray), guardrail_polylines (List[List[Tuple[int, int]]])
        output: None
        """
        for poly in guardrail_polylines:
            if len(poly) < settings.MIN_POINTS_FOR_SLOPE:
                continue
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                canvas,
                [pts],
                isClosed=False,
                color=settings.COLOR_BOUNDARY_GUARDRAIL_BGR,
                thickness=settings.BOUNDARY_GUARDRAIL_THICKNESS,
                lineType=cv2.LINE_AA,
            )

    @staticmethod
    def _draw_zone_dividers(
        canvas: np.ndarray,
        vision: VisionResult,
        width: int,
    ) -> None:
        """Draw dashed horizontal Near Zone and Far Preview ROI band dividers.

        input: canvas (np.ndarray), vision (VisionResult), width (int)
        output: None
        """
        height = canvas.shape[0]
        zone_specs = (
            (vision.slope.far_zone_y, "FAR PREVIEW", settings.COLOR_FAR_ZONE_LINE_BGR),
            (vision.slope.near_zone_y, "NEAR ZONE", settings.COLOR_NEAR_ZONE_LINE_BGR),
        )
        dash_len = settings.ZONE_DIVIDER_DASH_LEN_PX
        gap_len = settings.ZONE_DIVIDER_GAP_LEN_PX
        period = max(1, dash_len + gap_len)
        dash_cols = (np.arange(width, dtype=np.int32) % period) < dash_len
        for y_line, label, color in zone_specs:
            if y_line <= vision.roi_y_start or y_line >= height:
                continue
            canvas[y_line, dash_cols] = color
            cv2.putText(
                canvas,
                label,
                (
                    settings.HORIZON_LABEL_X_PX,
                    max(settings.HORIZON_LABEL_MIN_Y_PX, y_line - settings.HORIZON_LABEL_Y_OFFSET_PX),
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                settings.HORIZON_FONT_SCALE,
                color,
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_zone_targets(canvas: np.ndarray, vision: VisionResult) -> None:
        """Draw distinct visual beacons for detected Near and Far Preview target points.

        input: canvas (np.ndarray), vision (VisionResult)
        output: None
        """
        rad = settings.ZONE_TARGET_RADIUS_PX
        if vision.slope.near_target_point is not None:
            nx, ny = vision.slope.near_target_point
            cv2.circle(canvas, (nx, ny), rad + 1, settings.OVERLAY_OUTLINE_BGR, 2, cv2.LINE_AA)
            cv2.circle(canvas, (nx, ny), rad, settings.COLOR_NEAR_TARGET_BGR, 2, cv2.LINE_AA)
        if vision.slope.far_target_point is not None:
            fx, fy = vision.slope.far_target_point
            cv2.rectangle(
                canvas,
                (fx - rad, fy - rad),
                (fx + rad, fy + rad),
                settings.OVERLAY_OUTLINE_BGR,
                2,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                canvas,
                (fx - rad, fy - rad),
                (fx + rad, fy + rad),
                settings.COLOR_FAR_TARGET_BGR,
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_horizon_line(canvas: np.ndarray, roi_y: int, width: int) -> None:
        """Draw dashed ROI horizon divider separating classroom background from road.

        Description:
            Visually communicates the active horizon crop height in real time.

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            roi_y (int): Row coordinate of the ROI top edge.
            width (int): Image width in pixels.

        Returns:
            None.
        """
        dash_len = settings.HORIZON_DASH_LENGTH_PX
        gap_len = settings.HORIZON_GAP_LENGTH_PX
        period = max(1, dash_len + gap_len)
        dash_cols = (np.arange(width, dtype=np.int32) % period) < dash_len
        if 0 <= roi_y < canvas.shape[0]:
            canvas[roi_y, dash_cols] = settings.COLOR_HORIZON_LINE_BGR
        cv2.putText(
            canvas,
            "ROI HORIZON",
            (
                settings.HORIZON_LABEL_X_PX,
                max(settings.HORIZON_LABEL_MIN_Y_PX, roi_y - settings.HORIZON_LABEL_Y_OFFSET_PX),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.HORIZON_FONT_SCALE,
            settings.COLOR_HORIZON_LINE_BGR,
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_drivable_carpet(
        canvas: np.ndarray,
        left_boundary: list[Tuple[int, int]],
        right_boundary: list[Tuple[int, int]],
    ) -> None:
        """Alpha-blend a glowing cyan Tesla-style drivable lane carpet polygon.

        Description:
            Fills the polygon enclosed by left and right boundaries with
            translucent cyan so the detected lane stands out immediately.

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            left_boundary (list[Tuple[int, int]]): Left lane polyline points.
            right_boundary (list[Tuple[int, int]]): Right lane polyline points.

        Returns:
            None.
        """
        if len(left_boundary) < 2 or len(right_boundary) < 2:
            return
        h, w = canvas.shape[:2]
        polygon_pts = np.array(
            left_boundary + list(reversed(right_boundary)),
            dtype=np.int32,
        )
        x0 = max(0, int(np.min(polygon_pts[:, 0])))
        y0 = max(0, int(np.min(polygon_pts[:, 1])))
        x1 = min(w, int(np.max(polygon_pts[:, 0])) + 1)
        y1 = min(h, int(np.max(polygon_pts[:, 1])) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        sub = canvas[y0:y1, x0:x1]
        overlay = sub.copy()
        shifted_pts = polygon_pts - np.array([x0, y0], dtype=np.int32)
        cv2.fillPoly(overlay, [shifted_pts], settings.COLOR_CYAN_CARPET_BGR)
        cv2.addWeighted(
            overlay,
            settings.CARPET_ALPHA_BLEND,
            sub,
            1.0 - settings.CARPET_ALPHA_BLEND,
            0.0,
            dst=sub,
        )

    @staticmethod
    def _draw_checkpoint_circles(
        canvas: np.ndarray,
        dashed_points: list[Tuple[int, int]],
        roi_y_start: int,
        frame_height: int,
    ) -> None:
        """Draw perspective-scaled 3D shaded game-style checkpoint spheres with ground drop shadows on every real dash.

        input: canvas (np.ndarray), dashed_points (list[Tuple[int, int]]), roi_y_start (int), frame_height (int)
        output: None
        """
        if not dashed_points:
            return
        h, w = canvas.shape[:2]
        roi_span = float(max(1, frame_height - roi_y_start))
        radii: list[int] = []
        min_x = w
        min_y = h
        max_x = 0
        max_y = 0

        for cx, cy in dashed_points:
            depth_frac = max(0.0, min(1.0, float(cy - roi_y_start) / roi_span))
            ring_r = int(
                round(
                    settings.CHECKPOINT_RING_MIN_RADIUS_PX
                    + depth_frac
                    * float(
                        settings.CHECKPOINT_RING_MAX_RADIUS_PX
                        - settings.CHECKPOINT_RING_MIN_RADIUS_PX
                    )
                )
            )
            radii.append(ring_r)
            pad_r = ring_r + settings.CHECKPOINT_GLOW_EXTRA_RADIUS_PX + 2
            min_x = min(min_x, cx - pad_r)
            min_y = min(min_y, cy - pad_r)
            max_x = max(max_x, cx + pad_r + 1)
            max_y = max(max_y, cy + pad_r + int(round(ring_r * settings.SPHERE_3D_SHADOW_OFFSET_Y_RATIO)) + 2)

        # Render soft elliptical ground drop-shadows + subtle outer halo in one fast ROI blend
        bx0 = max(0, min_x)
        by0 = max(0, min_y)
        bx1 = min(w, max_x)
        by1 = min(h, max_y)
        if bx1 > bx0 and by1 > by0:
            sub = canvas[by0:by1, bx0:bx1]
            shadow_sub = sub.copy()
            for (cx, cy), ring_r in zip(dashed_points, radii):
                sh_cx = cx - bx0
                sh_cy = cy - by0 + int(round(float(ring_r) * settings.SPHERE_3D_SHADOW_OFFSET_Y_RATIO))
                ax_x = max(2, int(round(float(ring_r) * settings.SPHERE_3D_SHADOW_SCALE_X)))
                ax_y = max(1, int(round(float(ring_r) * settings.SPHERE_3D_SHADOW_SCALE_Y)))
                cv2.ellipse(
                    shadow_sub,
                    (sh_cx, sh_cy),
                    (ax_x, ax_y),
                    0.0,
                    0.0,
                    settings.SPHERE_3D_ELLIPSE_FULL_DEG,
                    settings.COLOR_SPHERE_3D_SHADOW_BGR,
                    -1,
                    cv2.LINE_AA,
                )
            cv2.addWeighted(
                shadow_sub,
                settings.SPHERE_3D_SHADOW_ALPHA,
                sub,
                1.0 - settings.SPHERE_3D_SHADOW_ALPHA,
                0.0,
                dst=sub,
            )

        # Draw layered 3D shaded orb (dark rim -> bright mid-sphere -> offset top-left specular highlight)
        for idx, ((cx, cy), ring_r) in enumerate(zip(dashed_points, radii), start=1):
            is_near = idx <= settings.DASH_PRIMARY_NEAR_COUNT
            dark_bgr = (
                settings.COLOR_SPHERE_3D_NEAR_DARK_BGR
                if is_near
                else settings.COLOR_SPHERE_3D_FAR_DARK_BGR
            )
            mid_bgr = (
                settings.COLOR_SPHERE_3D_NEAR_MID_BGR
                if is_near
                else settings.COLOR_SPHERE_3D_FAR_MID_BGR
            )
            spec_bgr = (
                settings.COLOR_SPHERE_3D_NEAR_SPEC_BGR
                if is_near
                else settings.COLOR_SPHERE_3D_FAR_SPEC_BGR
            )
            mid_r = max(2, int(round(float(ring_r) * settings.SPHERE_3D_MID_RADIUS_RATIO)))
            spec_r = max(1, int(round(float(ring_r) * settings.SPHERE_3D_SPEC_RADIUS_RATIO)))
            spec_dx = -max(1, int(round(float(ring_r) * settings.SPHERE_3D_SPEC_OFFSET_RATIO)))
            spec_dy = -max(1, int(round(float(ring_r) * settings.SPHERE_3D_SPEC_OFFSET_RATIO)))

            cv2.circle(canvas, (cx, cy), ring_r + 1, settings.OVERLAY_OUTLINE_BGR, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), ring_r, dark_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx + spec_dx // 2, cy + spec_dy // 2), mid_r, mid_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx + spec_dx, cy + spec_dy), spec_r, spec_bgr, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                str(idx),
                (cx + ring_r + settings.CHECKPOINT_INNER_DOT_RADIUS_PX, cy + settings.CHECKPOINT_INNER_DOT_RADIUS_PX),
                cv2.FONT_HERSHEY_SIMPLEX,
                settings.CHECKPOINT_INDEX_FONT_SCALE,
                settings.COLOR_HUD_TEXT_BGR,
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _compute_hud_scale(width: int, height: int) -> float:
        """Compute proportional HUD scale factor normalized to 1280x720 reference resolution.

        input: width (int), height (int) frame dimensions in pixels
        output: clamped HUD scale float in [HUD_SCALE_MIN, HUD_SCALE_MAX]
        """
        raw = min(
            float(width) / settings.HUD_REF_WIDTH_PX,
            float(height) / settings.HUD_REF_HEIGHT_PX,
        )
        return max(settings.HUD_SCALE_MIN, min(settings.HUD_SCALE_MAX, raw))

    @staticmethod
    def _draw_top_navigation_arrow(
        canvas: np.ndarray,
        nav_intent: str,
        nav_committed: bool,
        nav_confidence: float,
        upcoming_turn_label: str,
    ) -> None:
        """Draw a bold game-style top-center directional arrow banner scaled cleanly to frame resolution.

        input: canvas (np.ndarray), nav_intent (str), nav_committed (bool), nav_confidence (float), upcoming_turn_label (str)
        output: None
        """
        h, w = canvas.shape[:2]
        scale = max(
            settings.NAV_BANNER_SCALE_MIN,
            TeslaOverlayRenderer._compute_hud_scale(w, h),
        )
        bw = max(
            settings.NAV_BANNER_MIN_WIDTH_PX,
            min(
                int(round(settings.NAV_BANNER_WIDTH_PX * scale)),
                w // settings.NAV_BANNER_WIDTH_DIVISOR,
            ),
        )
        bh = max(
            settings.NAV_BANNER_MIN_RENDER_DIM_PX + settings.NAV_BANNER_MIN_HEIGHT_EXTRA_PX,
            int(round(settings.NAV_BANNER_HEIGHT_PX * scale)),
        )
        x0 = max(0, (w - bw) // 2)
        y0 = max(
            settings.NAV_BANNER_MIN_TOP_Y_PX,
            int(round(settings.NAV_BANNER_TOP_Y_PX * scale)),
        )
        x1 = min(w, x0 + bw)
        y1 = min(h, y0 + bh)
        min_dim = settings.NAV_BANNER_MIN_RENDER_DIM_PX
        if x1 <= x0 + min_dim or y1 <= y0 + min_dim:
            return

        if nav_intent == settings.NAV_INTENT_TURN_RIGHT:
            accent = settings.COLOR_NAV_LOCK_BGR if nav_committed else settings.COLOR_NAV_TURN_BGR
            title = "LOCK RIGHT" if nav_committed else "TURN RIGHT"
        elif nav_intent == settings.NAV_INTENT_TURN_LEFT:
            accent = settings.COLOR_NAV_LOCK_BGR if nav_committed else settings.COLOR_NAV_TURN_BGR
            title = "LOCK LEFT" if nav_committed else "TURN LEFT"
        else:
            accent = settings.COLOR_NAV_STRAIGHT_BGR
            title = "STRAIGHT"

        roi = canvas[y0:y1, x0:x1]
        bg = np.full_like(roi, settings.COLOR_HUD_BG_BGR)
        cv2.addWeighted(
            bg,
            settings.NAV_BANNER_BG_ALPHA,
            roi,
            1.0 - settings.NAV_BANNER_BG_ALPHA,
            0.0,
            dst=roi,
        )
        border_thick = 1 if scale < settings.NAV_BANNER_BORDER_THICK_SCALE_THRESH else 2
        cv2.rectangle(canvas, (x0, y0), (x1, y1), accent, border_thick, cv2.LINE_AA)

        # Draw crisp vector directional arrow icon on the left side of the banner
        sz = max(
            settings.NAV_BANNER_MIN_ARROW_SIZE_PX,
            int(round(settings.NAV_BANNER_ARROW_SIZE_PX * scale)),
        )
        pad_x = max(
            settings.NAV_BANNER_MIN_ARROW_PAD_X_PX,
            int(round(settings.NAV_BANNER_ARROW_PAD_X_PX * scale)),
        )
        acx = x0 + sz + pad_x
        acy = y0 + (bh // 2)
        arrow_t = max(
            settings.NAV_BANNER_MIN_ARROW_THICK_PX,
            int(round(settings.NAV_BANNER_ARROW_THICKNESS_PX * scale)),
        )
        stem_dx = max(2, sz // settings.NAV_BANNER_TURN_STEM_DIV_X)
        elbow_dy = max(2, sz // settings.NAV_BANNER_TURN_ELBOW_DIV_Y)
        if nav_intent == settings.NAV_INTENT_STRAIGHT:
            cv2.arrowedLine(
                canvas,
                (acx, acy + sz // 2),
                (acx, acy - sz // 2),
                accent,
                arrow_t,
                cv2.LINE_AA,
                tipLength=settings.NAV_BANNER_ARROW_TIP_STRAIGHT,
            )
        elif nav_intent == settings.NAV_INTENT_TURN_RIGHT:
            cv2.line(canvas, (acx - stem_dx, acy + sz // 2), (acx - stem_dx, acy - elbow_dy), accent, arrow_t, cv2.LINE_AA)
            cv2.arrowedLine(
                canvas,
                (acx - stem_dx, acy - elbow_dy),
                (acx + sz // 2, acy - elbow_dy),
                accent,
                arrow_t,
                cv2.LINE_AA,
                tipLength=settings.NAV_BANNER_ARROW_TIP_TURN,
            )
        else:
            cv2.line(canvas, (acx + stem_dx, acy + sz // 2), (acx + stem_dx, acy - elbow_dy), accent, arrow_t, cv2.LINE_AA)
            cv2.arrowedLine(
                canvas,
                (acx + stem_dx, acy - elbow_dy),
                (acx - sz // 2, acy - elbow_dy),
                accent,
                arrow_t,
                cv2.LINE_AA,
                tipLength=settings.NAV_BANNER_ARROW_TIP_TURN,
            )

        tx = acx + sz // 2 + max(
            settings.NAV_BANNER_MIN_TEXT_GAP_X_PX,
            int(round(settings.NAV_BANNER_TEXT_GAP_X_PX * scale)),
        )
        title_thick = 1 if scale < settings.NAV_BANNER_TITLE_THICK_SCALE_THRESH else 2
        cv2.putText(
            canvas,
            title,
            (
                tx,
                y0 + max(
                    settings.NAV_BANNER_MIN_TITLE_Y_OFFSET_PX,
                    int(round(settings.NAV_BANNER_TITLE_Y_OFFSET_PX * scale)),
                ),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.NAV_BANNER_FONT_SCALE * scale,
            accent,
            title_thick,
            cv2.LINE_AA,
        )
        sub_lbl = f"NEXT: {upcoming_turn_label}" if upcoming_turn_label else f"CONF: {int(round(nav_confidence * settings.PERCENT_SCALE))}%"
        cv2.putText(
            canvas,
            sub_lbl,
            (
                tx,
                y0 + max(
                    settings.NAV_BANNER_MIN_SUB_Y_OFFSET_PX,
                    int(round(settings.NAV_BANNER_SUB_Y_OFFSET_PX * scale)),
                ),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.NAV_BANNER_SUB_FONT_SCALE * scale,
            settings.COLOR_HUD_TEXT_BGR,
            1,
            cv2.LINE_AA,
        )
        # Compact bottom confidence meter bar
        pad_r = max(
            settings.NAV_BANNER_MIN_BAR_PAD_RIGHT_PX,
            int(round(settings.NAV_BANNER_BAR_PAD_RIGHT_PX * scale)),
        )
        bar_y0 = y1 - max(
            settings.NAV_BANNER_MIN_BAR_TOP_FROM_BOT_PX,
            int(round(settings.NAV_BANNER_BAR_TOP_FROM_BOT_PX * scale)),
        )
        bar_y1 = y1 - max(
            settings.NAV_BANNER_MIN_BAR_BOT_FROM_BOT_PX,
            int(round(settings.NAV_BANNER_BAR_BOT_FROM_BOT_PX * scale)),
        )
        bar_w = max(1, x1 - tx - pad_r)
        fill_w = max(0, min(bar_w, int(round(float(bar_w) * max(0.0, min(1.0, nav_confidence))))))
        cv2.rectangle(canvas, (tx, bar_y0), (x1 - pad_r, bar_y1), settings.OVERLAY_OUTLINE_BGR, -1)
        if fill_w > 0:
            cv2.rectangle(canvas, (tx, bar_y0), (tx + fill_w, bar_y1), accent, -1)

    @staticmethod
    def _draw_boundaries_and_dashes(
        canvas: np.ndarray,
        left_boundary: list[Tuple[int, int]],
        right_boundary: list[Tuple[int, int]],
        dashed_points: list[Tuple[int, int]],
    ) -> None:
        """Draw crisp left/right lane boundary lines and center-dash beacons.

        Description:
            Renders left/right boundaries with subtle outer contrast strokes
            and marks each detected dashed center segment cleanly.

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            left_boundary (list[Tuple[int, int]]): Left boundary polyline.
            right_boundary (list[Tuple[int, int]]): Right boundary polyline.
            dashed_points (list[Tuple[int, int]]): Matched center-dash pixels.

        Returns:
            None.
        """
        for boundary, color in (
            (left_boundary, settings.COLOR_LEFT_BORDER_BGR),
            (right_boundary, settings.COLOR_RIGHT_BORDER_BGR),
        ):
            if len(boundary) >= 2:
                pts = np.array(boundary, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(
                    canvas,
                    [pts],
                    isClosed=False,
                    color=settings.OVERLAY_OUTLINE_BGR,
                    thickness=settings.OVERLAY_LINE_THICKNESS + 2,
                    lineType=cv2.LINE_AA,
                )
                cv2.polylines(
                    canvas,
                    [pts],
                    isClosed=False,
                    color=color,
                    thickness=settings.OVERLAY_LINE_THICKNESS,
                    lineType=cv2.LINE_AA,
                )

        # Crisp neon markers on every chained dash centroid; highlight the
        # primary NEAR dashes (P_0, P_1, P_2) distinctly with glowing rings!
        d_rad = settings.DASH_MARKER_DIAMOND_HALF_PX
        for idx, (dx_pt, dy_pt) in enumerate(dashed_points):
            is_primary_near = idx < settings.DASH_PRIMARY_NEAR_COUNT
            fill_color = (
                settings.COLOR_NEAR_DASH_MARKING_BGR
                if is_primary_near
                else settings.COLOR_DASHED_MARKING_BGR
            )
            diamond = np.array(
                [
                    (dx_pt, dy_pt - d_rad),
                    (dx_pt + d_rad, dy_pt),
                    (dx_pt, dy_pt + d_rad),
                    (dx_pt - d_rad, dy_pt),
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(canvas, [diamond], fill_color)
            cv2.polylines(
                canvas,
                [diamond],
                isClosed=True,
                color=settings.OVERLAY_OUTLINE_BGR,
                thickness=2,
                lineType=cv2.LINE_AA,
            )
            if is_primary_near:
                cv2.circle(
                    canvas,
                    (dx_pt, dy_pt),
                    settings.NEAR_DASH_MARKER_RADIUS_PX,
                    settings.COLOR_SLOPE_VECTOR_BGR,
                    2,
                    cv2.LINE_AA,
                )

    @staticmethod
    def _draw_slope_vectors(canvas: np.ndarray, vision: VisionResult) -> None:
        """Draw color-coded near-field and far-field dashed-line slope vectors.

        Description:
            Visualizes bottom-up segment heading vectors computed by
            ``SlopeAnalyzer``, prioritizing direct consecutive dashed segments
            and distinguishing immediate near-field vectors (neon green) from
            upcoming lookahead curve vectors (amber-orange).

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            vision (VisionResult): Vision output containing slope segments.

        Returns:
            None.
        """
        segments = (
            vision.slope.dash_segments
            if len(vision.slope.dash_segments) >= settings.MIN_POINTS_FOR_SLOPE
            else vision.slope.segments
        )
        if not segments:
            return
        split_idx = max(1, int(round(len(segments) * settings.NEAR_SLOPE_SPLIT_FRACTION)))
        step = max(1, len(segments) // settings.SLOPE_ARROW_DIVISOR)
        for seg_idx in range(0, len(segments), step):
            seg = segments[seg_idx]
            vec_color = (
                settings.COLOR_SLOPE_VECTOR_BGR
                if seg_idx < split_idx
                else settings.COLOR_FAR_SLOPE_VECTOR_BGR
            )
            cv2.arrowedLine(
                canvas,
                seg.start,
                seg.end,
                vec_color,
                2,
                cv2.LINE_AA,
                tipLength=settings.SLOPE_ARROW_TIP_LENGTH,
            )

    @staticmethod
    def _draw_yellow_center_line(
        canvas: np.ndarray,
        center_points: list[Tuple[int, int]],
    ) -> None:
        """Draw the bright YELLOW computed lane center trajectory with dark halo.

        Description:
            Satisfies the assignment requirement to mark the lane center clearly
            in BRIGHT YELLOW, outlined darkly for maximum legibility on white mats.

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            center_points (list[Tuple[int, int]]): Bottom-to-top center trajectory.

        Returns:
            None.
        """
        pts = np.array(center_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            canvas,
            [pts],
            isClosed=False,
            color=settings.OVERLAY_OUTLINE_BGR,
            thickness=settings.CENTER_LINE_THICKNESS + settings.CENTER_OUTLINE_EXTRA_PX,
            lineType=cv2.LINE_AA,
        )
        cv2.polylines(
            canvas,
            [pts],
            isClosed=False,
            color=settings.COLOR_YELLOW_CENTER_BGR,
            thickness=settings.CENTER_LINE_THICKNESS,
            lineType=cv2.LINE_AA,
        )

    def _draw_target_reticle(
        self,
        canvas: np.ndarray,
        target_point: Tuple[int, int],
    ) -> None:
        """Draw a pulsing futuristic lookahead target reticle on the centerline.

        Description:
            Highlights the exact lookahead point steering the PID controller.

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            target_point (Tuple[int, int]): Full-frame ``(x, y)`` lookahead pixel.

        Returns:
            None.
        """
        pulse = int(
            round(
                settings.RETICLE_PULSE_AMPLITUDE_PX
                * math.sin(self._tick * settings.RETICLE_PULSE_SPEED_RAD)
            )
        )
        outer_r = settings.RETICLE_BASE_RADIUS_PX + pulse
        cx, cy = target_point
        cross = settings.RETICLE_CROSSHAIR_LEN_PX
        cv2.circle(canvas, (cx, cy), outer_r + 1, settings.OVERLAY_OUTLINE_BGR, 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), outer_r, settings.COLOR_TARGET_RETICLE_BGR, 2, cv2.LINE_AA)
        cv2.circle(
            canvas,
            (cx, cy),
            settings.RETICLE_INNER_RADIUS_PX,
            settings.COLOR_YELLOW_CENTER_BGR,
            -1,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (cx - outer_r - cross, cy),
            (cx - cross, cy),
            settings.COLOR_TARGET_RETICLE_BGR,
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (cx + cross, cy),
            (cx + outer_r + cross, cy),
            settings.COLOR_TARGET_RETICLE_BGR,
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_debug_pip(
        canvas: np.ndarray,
        debug_mask: np.ndarray,
        width: int,
        height: int,
    ) -> None:
        """Composite a Picture-in-Picture CV debug mask in the top-right corner.

        Description:
            Displays the isolated road mask, edges, and adaptive contrast
            markings without obscuring the primary FPV driving field.

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            debug_mask (np.ndarray): Colorized ROI debug image.
            width (int): Full frame width in pixels.
            height (int): Full frame height in pixels.

        Returns:
            None.
        """
        pip_w = max(
            settings.HUD_PIP_MIN_WIDTH_PX,
            int(round(width * settings.HUD_PIP_WIDTH_RATIO)),
        )
        aspect = float(debug_mask.shape[0]) / float(max(1, debug_mask.shape[1]))
        pip_h = max(settings.HUD_PIP_MIN_HEIGHT_PX, int(round(pip_w * aspect)))
        margin = settings.HUD_PIP_MARGIN_PX
        if pip_h + margin * 2 >= height or pip_w + margin * 2 >= width:
            return

        resized = cv2.resize(debug_mask, (pip_w, pip_h), interpolation=cv2.INTER_AREA)
        x0 = width - pip_w - margin
        y0 = margin
        canvas[y0 : y0 + pip_h, x0 : x0 + pip_w] = resized
        cv2.putText(
            canvas,
            "CV DEBUG MASK",
            (
                x0 + settings.HUD_PIP_LABEL_OFFSET_X_PX,
                y0 + settings.HUD_PIP_LABEL_OFFSET_Y_PX,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            settings.HUD_PIP_FONT_SCALE,
            settings.COLOR_HUD_TEXT_BGR,
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_hud_panel(
        canvas: np.ndarray,
        vision: VisionResult,
        wheel_pct: float,
        speed_pct: float,
        fps: float,
        mode: str,
        drive_state: str = settings.DRIVE_STATE_NORMAL,
        corner_phase: str = settings.CORNER_PHASE_STRAIGHT,
        speed_state: str = settings.SPEED_STATE_STRAIGHT,
        upcoming_turn_label: str = "",
        turn_memory_active: bool = False,
        control_tier: str = settings.CONTROL_TIER_DASHED_TRACK,
        frame_age_ms: Optional[float] = None,
    ) -> None:
        """Draw translucent top-left telemetry HUD showing tier state, guardrail, age, and next turn.

        input: canvas (np.ndarray), vision (VisionResult), wheel_pct (float), speed_pct (float), fps (float), mode (str), drive_state (str), corner_phase (str), speed_state (str), upcoming_turn_label (str), turn_memory_active (bool), control_tier (str), frame_age_ms (Optional[float])
        output: None
        """
        pol_short = (
            "DARK/LIGHT"
            if vision.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
            else "LIGHT/DARK"
        )
        pol_prefix = "AUTO" if vision.polarity_setting == settings.POLARITY_AUTO else "MANUAL"
        lock_status = (
            f"DASH x{len(vision.tracking.dashed_points)}"
            if vision.tracking.detected
            else ("TURN_MEM" if (vision.tracking.using_turn_memory or turn_memory_active) else "SEARCH")
        )

        # Clean unified on-screen 3-tier driving state badge
        if (
            control_tier == settings.CONTROL_TIER_REVERSE_COUNTER
            or drive_state
            in (
                settings.DRIVE_STATE_RECOVERY_REVERSE,
                settings.DRIVE_STATE_SHORT_REVERSE_REACQUIRE,
            )
        ):
            headline_state = settings.CONTROL_TIER_REVERSE_COUNTER
            state_color = settings.COLOR_PHASE_RECOVERY_BGR
        elif control_tier == settings.CONTROL_TIER_BOUNDARY_TURN or turn_memory_active:
            suffix = f" ({upcoming_turn_label})" if upcoming_turn_label else ""
            headline_state = f"{settings.CONTROL_TIER_BOUNDARY_TURN}{suffix}"
            state_color = settings.COLOR_PHASE_APPROACH_BGR
        else:
            headline_state = f"{settings.CONTROL_TIER_DASHED_TRACK} ({speed_state})"
            state_color = (
                settings.COLOR_PHASE_APEX_BGR
                if corner_phase == settings.CORNER_PHASE_APEX_ACCEL
                else settings.COLOR_PHASE_STRAIGHT_BGR
            )

        if upcoming_turn_label == "RIGHT":
            next_turn_text = "NEXT: >> RIGHT"
            next_turn_color = settings.COLOR_PHASE_APPROACH_BGR
        elif upcoming_turn_label == "LEFT":
            next_turn_text = "NEXT: << LEFT"
            next_turn_color = settings.COLOR_PHASE_APPROACH_BGR
        else:
            next_turn_text = "NEXT: CLEAR"
            next_turn_color = settings.COLOR_PHASE_STRAIGHT_BGR

        age_part = f" Age:{frame_age_ms:.0f}ms" if frame_age_ms is not None else ""
        wall_short = (
            f"W:{vision.boundary_side[:1]}({vision.boundary_margin:.2f},{vision.front_wall_distance_norm:.2f})"
            if vision.boundary_visible
            else "W:NONE"
        )

        h, w = canvas.shape[:2]
        scale = TeslaOverlayRenderer._compute_hud_scale(w, h)
        font_ratio = max(settings.HUD_FONT_SCALE_MIN_RATIO, scale)
        f_pri = settings.HUD_PRIMARY_FONT_SCALE * font_ratio
        f_sec = settings.HUD_SECONDARY_FONT_SCALE * font_ratio

        safe_lat_ms = TeslaOverlayRenderer._sanitize_metric(vision.processing_ms, default=0.0, min_val=0.0)
        safe_conf = TeslaOverlayRenderer._sanitize_metric(vision.confidence, default=0.0, min_val=0.0, max_val=1.0)
        safe_bend = TeslaOverlayRenderer._sanitize_metric(vision.bend_metric, default=0.0, min_val=0.0)
        safe_en = TeslaOverlayRenderer._sanitize_metric(vision.e_near, default=0.0)
        safe_ef = TeslaOverlayRenderer._sanitize_metric(vision.e_far, default=0.0)
        safe_ns = TeslaOverlayRenderer._sanitize_metric(vision.near_slope, default=0.0)

        lines = [
            (
                f"Wheel: {wheel_pct:5.1f}%  Speed: {speed_pct:5.1f}%",
                settings.COLOR_YELLOW_CENTER_BGR,
                f_pri,
            ),
            (
                f"FPS:{fps:4.1f} Lat:{safe_lat_ms:3.1f}ms{age_part}",
                settings.COLOR_HUD_TEXT_BGR,
                f_sec,
            ),
            (
                f"{pol_prefix}({pol_short}) {wall_short}",
                settings.COLOR_HUD_TEXT_BGR,
                f_sec,
            ),
            (
                f"{mode}  Conf:{safe_conf:.2f} ({lock_status})",
                settings.COLOR_HUD_TEXT_BGR,
                f_sec,
            ),
            (
                f"B:{safe_bend:.2f} eN:{safe_en:+.2f} eF:{safe_ef:+.2f} N:{safe_ns:+.2f}",
                settings.COLOR_SLOPE_VECTOR_BGR,
                f_sec,
            ),
            (
                f"{headline_state}",
                state_color,
                f_sec,
            ),
            (
                f"{next_turn_text} | {drive_state}",
                next_turn_color,
                f_sec,
            ),
        ]

        panel_x = max(
            settings.HUD_PANEL_MIN_MARGIN_PX,
            int(round(settings.HUD_PANEL_X_PX * scale)),
        )
        panel_y = max(
            settings.HUD_PANEL_MIN_MARGIN_PX,
            int(round(settings.HUD_PANEL_Y_PX * scale)),
        )
        pad_x = max(
            settings.HUD_PANEL_MIN_PAD_X_PX,
            int(round(settings.HUD_TEXT_OFFSET_X_PX * scale)),
        )
        start_y = max(
            settings.HUD_PANEL_MIN_START_Y_PX,
            int(round(settings.HUD_TEXT_START_Y_PX * font_ratio)),
        )
        line_step = max(
            settings.HUD_PANEL_MIN_LINE_STEP_PX,
            int(round(settings.HUD_TEXT_LINE_STEP_PX * font_ratio)),
        )

        max_text_w = 0
        for text, _, font_scale in lines:
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            if tw > max_text_w:
                max_text_w = tw
        max_allowed_w = int(round(float(w) * settings.HUD_PANEL_MAX_WIDTH_RATIO))
        panel_w = min(
            max(max_allowed_w, int(round(settings.HUD_PANEL_WIDTH_PX * scale))),
            max_text_w + pad_x * 2 + settings.HUD_PANEL_TEXT_EXTRA_PAD_PX,
        )
        panel_w = min(panel_w, max(1, w - panel_x * 2))
        bottom_pad = max(
            settings.HUD_PANEL_MIN_BOTTOM_PAD_PX,
            int(round(settings.HUD_PANEL_BOTTOM_PAD_PX * scale)),
        )
        panel_h = min(
            max(1, h - panel_y * 2),
            start_y + (len(lines) - 1) * line_step + bottom_pad,
        )
        if panel_x + panel_w < w and panel_y + panel_h < h:
            sub = canvas[panel_y : panel_y + panel_h, panel_x : panel_x + panel_w]
            bg_block = np.empty_like(sub)
            bg_block[:] = settings.COLOR_HUD_BG_BGR
            cv2.addWeighted(
                bg_block,
                settings.HUD_PANEL_ALPHA,
                sub,
                1.0 - settings.HUD_PANEL_ALPHA,
                0.0,
                dst=sub,
            )
            cv2.rectangle(
                canvas,
                (panel_x, panel_y),
                (panel_x + panel_w, panel_y + panel_h),
                settings.COLOR_CYAN_CARPET_BGR,
                1,
                cv2.LINE_AA,
            )

        for idx, (text, color, font_scale) in enumerate(lines):
            y_pos = panel_y + start_y + idx * line_step
            cv2.putText(
                canvas,
                text,
                (panel_x + pad_x, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                1,
                cv2.LINE_AA,
            )
