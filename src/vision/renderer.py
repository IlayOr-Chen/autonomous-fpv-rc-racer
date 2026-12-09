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
from typing import Tuple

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
    ) -> np.ndarray:
        """Draw full Tesla-style AR overlay and telemetry HUD onto a copy of the frame.

        Description:
            Composites the glowing cyan lane carpet, lane edges, near/far
            dashed-line slope vectors, bright YELLOW centerline, lookahead
            reticle, optional horizon line, optional CV debug mask PiP, and
            live telemetry HUD panel including corner phase and drive state.

        Args:
            frame_bgr (np.ndarray): Original raw BGR camera frame.
            vision (VisionResult): Output of ``ColorAgnosticVisionPipeline``.
            wheel_pct (float): Current steering command in [0.0, 100.0]%.
            speed_pct (float): Current speed command in [-100.0, 100.0]%.
            fps (float): Measured processing/display FPS.
            mode (str): Active mode badge (``AUTONOMOUS``, ``MANUAL``, ``STOPPED``).
            show_horizon (bool): Draw the configurable ROI horizon crop line.
            show_debug_mask (bool): Overlay Picture-in-Picture CV debug mask.
            drive_state (str): Active autonomous state machine label.
            corner_phase (str): Active Slow-In/Fast-Out cornering phase label
                (``STRAIGHT``, ``BRAKE_ENTRY``, ``APEX_ACCEL``, or ``REVERSE_RECOVERY``).

        Returns:
            np.ndarray: Annotated BGR image with full AR HUD overlay.
        """
        self._tick += 1
        canvas = frame_bgr.copy()
        height, width = canvas.shape[:2]

        if show_horizon:
            self._draw_horizon_line(canvas, vision.roi_y_start, width)

        tracking = vision.tracking
        if len(tracking.center_points) >= settings.MIN_POINTS_FOR_SLOPE:
            self._draw_drivable_carpet(canvas, tracking.left_boundary, tracking.right_boundary)
            self._draw_boundaries_and_dashes(
                canvas,
                tracking.left_boundary,
                tracking.right_boundary,
                tracking.dashed_points,
            )
            self._draw_slope_vectors(canvas, vision)
            self._draw_yellow_center_line(canvas, tracking.center_points)
            self._draw_target_reticle(canvas, vision.slope.target_point)

        if show_debug_mask and vision.debug_mask is not None and vision.debug_mask.size > 0:
            self._draw_debug_pip(canvas, vision.debug_mask, width, height)

        self._draw_hud_panel(
            canvas=canvas,
            vision=vision,
            wheel_pct=wheel_pct,
            speed_pct=speed_pct,
            fps=fps,
            mode=mode,
            drive_state=drive_state,
            corner_phase=corner_phase,
        )
        return canvas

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
        x = 0
        while x < width:
            x_end = min(width - 1, x + dash_len)
            cv2.line(
                canvas,
                (x, roi_y),
                (x_end, roi_y),
                settings.COLOR_HORIZON_LINE_BGR,
                1,
                cv2.LINE_AA,
            )
            x += dash_len + gap_len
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
        polygon_pts = np.array(
            left_boundary + list(reversed(right_boundary)),
            dtype=np.int32,
        )
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [polygon_pts], settings.COLOR_CYAN_CARPET_BGR)
        cv2.addWeighted(
            overlay,
            settings.CARPET_ALPHA_BLEND,
            canvas,
            1.0 - settings.CARPET_ALPHA_BLEND,
            0.0,
            dst=canvas,
        )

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
    ) -> None:
        """Draw sleek translucent dark telemetry HUD in the top-left corner.

        Description:
            Displays exact required control percentages (`Wheel: XX%`,
            `Speed: XX%`), FPS, latency in ms, active polarity label, mode,
            near/far dashed-line slopes (`N/F/d`), and color-coded racing
            corner phase (`STRAIGHT`, `BRAKE_ENTRY`, `APEX_ACCEL`,
            `REVERSE_RECOVERY`).

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            vision (VisionResult): Vision metadata (polarity, latency, slopes).
            wheel_pct (float): Current steering command in [0, 100]%.
            speed_pct (float): Current speed command in [-100, 100]%.
            fps (float): Current FPS measurement.
            mode (str): Active mode string.
            drive_state (str): Active driving state machine label.
            corner_phase (str): Active Slow-In/Fast-Out racing phase label.

        Returns:
            None.
        """
        pol_short = (
            "DARK/LIGHT"
            if vision.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
            else "LIGHT/DARK"
        )
        pol_prefix = "AUTO" if vision.polarity_setting == settings.POLARITY_AUTO else "MANUAL"
        lock_status = (
            "LOCKED"
            if vision.tracking.detected
            else ("MEMORY" if vision.tracking.using_turn_memory else "SEARCH")
        )

        phase_color_map = {
            settings.CORNER_PHASE_STRAIGHT: settings.COLOR_PHASE_STRAIGHT_BGR,
            settings.CORNER_PHASE_BRAKE_ENTRY: settings.COLOR_PHASE_BRAKE_BGR,
            settings.CORNER_PHASE_APEX_ACCEL: settings.COLOR_PHASE_APEX_BGR,
            settings.CORNER_PHASE_REVERSE_RECOVERY: settings.COLOR_PHASE_RECOVERY_BGR,
        }
        phase_color = phase_color_map.get(corner_phase, settings.COLOR_HUD_TEXT_BGR)

        conf_pct = vision.tracking.confidence * settings.PERCENT_SCALE
        lines = [
            (
                f"Wheel: {wheel_pct:5.1f}%   Speed: {speed_pct:5.1f}%",
                settings.COLOR_YELLOW_CENTER_BGR,
                settings.HUD_PRIMARY_FONT_SCALE,
            ),
            (
                f"FPS: {fps:4.1f}   Latency: {vision.processing_ms:4.1f} ms",
                settings.COLOR_HUD_TEXT_BGR,
                settings.HUD_SECONDARY_FONT_SCALE,
            ),
            (
                f"Polarity: {pol_prefix} ({pol_short})",
                settings.COLOR_HUD_TEXT_BGR,
                settings.HUD_SECONDARY_FONT_SCALE,
            ),
            (
                f"Mode: {mode}   Lane: {lock_status} ({conf_pct:3.0f}%)",
                settings.COLOR_HUD_TEXT_BGR,
                settings.HUD_SECONDARY_FONT_SCALE,
            ),
            (
                f"Slope N:{vision.near_slope:+.2f}  F:{vision.far_slope:+.2f}  d:{vision.curvature_delta:+.2f}",
                settings.COLOR_SLOPE_VECTOR_BGR,
                settings.HUD_SECONDARY_FONT_SCALE,
            ),
            (
                f"PHASE: {corner_phase}  |  {drive_state}",
                phase_color,
                settings.HUD_SECONDARY_FONT_SCALE,
            ),
        ]

        panel_x = settings.HUD_PANEL_X_PX
        panel_y = settings.HUD_PANEL_Y_PX
        panel_w = settings.HUD_PANEL_WIDTH_PX
        panel_h = settings.HUD_PANEL_HEIGHT_PX
        if panel_x + panel_w < canvas.shape[1] and panel_y + panel_h < canvas.shape[0]:
            overlay = canvas.copy()
            cv2.rectangle(
                overlay,
                (panel_x, panel_y),
                (panel_x + panel_w, panel_y + panel_h),
                settings.COLOR_HUD_BG_BGR,
                -1,
            )
            cv2.addWeighted(
                overlay,
                settings.HUD_PANEL_ALPHA,
                canvas,
                1.0 - settings.HUD_PANEL_ALPHA,
                0.0,
                dst=canvas,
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
            y_pos = (
                panel_y
                + settings.HUD_TEXT_START_Y_PX
                + idx * settings.HUD_TEXT_LINE_STEP_PX
            )
            cv2.putText(
                canvas,
                text,
                (panel_x + settings.HUD_TEXT_OFFSET_X_PX, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                1,
                cv2.LINE_AA,
            )
