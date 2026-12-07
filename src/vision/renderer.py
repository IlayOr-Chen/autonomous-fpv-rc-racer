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
    ) -> np.ndarray:
        """Draw full Tesla-style AR overlay and telemetry HUD onto a copy of the frame.

        Description:
            Composites the glowing cyan lane carpet, lane edges, slope vectors,
            bright YELLOW centerline, lookahead reticle, optional horizon line,
            optional CV debug mask PiP, and live telemetry HUD panel.

        Args:
            frame_bgr (np.ndarray): Original raw BGR camera frame.
            vision (VisionResult): Output of ``ColorAgnosticVisionPipeline``.
            wheel_pct (float): Current steering command in [0.0, 100.0]%.
            speed_pct (float): Current speed command in [0.0, 100.0]%.
            fps (float): Measured processing/display FPS.
            mode (str): Active mode badge (``AUTONOMOUS``, ``MANUAL``, ``STOPPED``).
            show_horizon (bool): Draw the configurable ROI horizon crop line.
            show_debug_mask (bool): Overlay Picture-in-Picture CV debug mask.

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
        dash_len = 14
        gap_len = 10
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
            (10, max(16, roi_y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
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

        for pt in dashed_points:
            cv2.circle(canvas, pt, 5, settings.OVERLAY_OUTLINE_BGR, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 3, settings.COLOR_DASHED_MARKING_BGR, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_slope_vectors(canvas: np.ndarray, vision: VisionResult) -> None:
        """Draw neon-green segment slope arrows along the tracked lane trajectory.

        Description:
            Visualizes the segment-by-segment ``dx/dy`` heading vectors computed
            by ``SlopeAnalyzer``.

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            vision (VisionResult): Vision output containing ``slope.segments``.

        Returns:
            None.
        """
        segments = vision.slope.segments
        step = max(1, len(segments) // 4)
        for seg in segments[::step]:
            cv2.arrowedLine(
                canvas,
                seg.start,
                seg.end,
                settings.COLOR_SLOPE_VECTOR_BGR,
                2,
                cv2.LINE_AA,
                tipLength=0.35,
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
            thickness=settings.CENTER_LINE_THICKNESS + 4,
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
        pulse = int(round(3.0 * math.sin(self._tick * 0.25)))
        outer_r = 12 + pulse
        cx, cy = target_point
        cv2.circle(canvas, (cx, cy), outer_r + 1, settings.OVERLAY_OUTLINE_BGR, 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), outer_r, settings.COLOR_TARGET_RETICLE_BGR, 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 4, settings.COLOR_YELLOW_CENTER_BGR, -1, cv2.LINE_AA)
        cv2.line(canvas, (cx - outer_r - 5, cy), (cx - 5, cy), settings.COLOR_TARGET_RETICLE_BGR, 1, cv2.LINE_AA)
        cv2.line(canvas, (cx + 5, cy), (cx + outer_r + 5, cy), settings.COLOR_TARGET_RETICLE_BGR, 1, cv2.LINE_AA)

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
        pip_w = max(120, int(round(width * settings.HUD_PIP_WIDTH_RATIO)))
        aspect = float(debug_mask.shape[0]) / float(max(1, debug_mask.shape[1]))
        pip_h = max(48, int(round(pip_w * aspect)))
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
            (x0 + 6, y0 + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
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
    ) -> None:
        """Draw sleek translucent dark telemetry HUD in the top-left corner.

        Description:
            Displays exact required control percentages (`Wheel: XX%`,
            `Speed: XX%`), FPS, latency in ms, active polarity label, and mode.

        Args:
            canvas (np.ndarray): Mutable BGR image buffer.
            vision (VisionResult): Vision metadata (polarity, latency, confidence).
            wheel_pct (float): Current steering command in [0, 100]%.
            speed_pct (float): Current speed command in [0, 100]%.
            fps (float): Current FPS measurement.
            mode (str): Active mode string.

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

        lines = [
            f"Wheel: {wheel_pct:5.1f}%   Speed: {speed_pct:5.1f}%",
            f"FPS: {fps:4.1f}   Latency: {vision.processing_ms:4.1f} ms",
            f"Polarity: {pol_prefix} ({pol_short})",
            f"Mode: {mode}   Lane: {lock_status} ({vision.tracking.confidence * 100.0:3.0f}%)",
        ]

        panel_x, panel_y = 12, 12
        panel_w, panel_h = 335, 96
        if panel_x + panel_w < canvas.shape[1] and panel_y + panel_h < canvas.shape[0]:
            overlay = canvas.copy()
            cv2.rectangle(
                overlay,
                (panel_x, panel_y),
                (panel_x + panel_w, panel_y + panel_h),
                settings.COLOR_HUD_BG_BGR,
                -1,
            )
            cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, dst=canvas)
            cv2.rectangle(
                canvas,
                (panel_x, panel_y),
                (panel_x + panel_w, panel_y + panel_h),
                settings.COLOR_CYAN_CARPET_BGR,
                1,
                cv2.LINE_AA,
            )

        for idx, text in enumerate(lines):
            y_pos = panel_y + 22 + idx * 21
            color = (
                settings.COLOR_YELLOW_CENTER_BGR
                if idx == 0
                else settings.COLOR_HUD_TEXT_BGR
            )
            cv2.putText(
                canvas,
                text,
                (panel_x + 10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48 if idx == 0 else 0.43,
                color,
                1,
                cv2.LINE_AA,
            )
