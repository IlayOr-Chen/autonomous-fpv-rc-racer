"""Unit tests for the color-agnostic vision pipeline and Tesla AR renderer.

Description:
    Validates automatic polarity detection on both white-mat and dark-mat
    synthetic FPV frames, identical color-agnostic left/right curve tracking,
    upper-frame clutter rejection, adjacent-lane immunity, single-border
    hairpin fallback, blind turn memory, and bright yellow AR rendering.
"""

from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np
import pytest

from scripts.track_setup import estimate_horizon_cutoff_from_frames
from src.config import ProfileManager, TunableProfile, settings
from src.control import AutopilotController
from src.vision import (
    ColorAgnosticVisionPipeline,
    GroundPlaneProjector,
    LaneTrackingResult,
    RoadBoundaryObserver,
    SlopeAnalysis,
    SlopeAnalyzer,
    TemporalLaneFilter,
    TeslaOverlayRenderer,
)
from src.vision.lane_tracker import BottomUpLaneTracker
from src.vision.preprocessor import ColorAgnosticPreprocessor


class TestColorAgnosticVisionPipeline:
    """Verifies color-agnostic preprocessing, tracking, and slope integration.

    Description:
        Exercises the complete ``ColorAgnosticVisionPipeline`` on diverse
        synthetic lighting and geometry conditions.
    """

    def test_auto_polarity_detects_light_and_dark_tracks_identically(
        self,
        white_mat_straight_frame: np.ndarray,
        dark_mat_straight_frame: np.ndarray,
    ) -> None:
        """Verify AUTO polarity identifies dark-on-light and light-on-dark roads accurately.

        Description:
            Processes a white mat with black lines, resets, and processes a
            dark asphalt mat with white lines; confirms both achieve centered
            lane lock with opposite resolved polarities.

        Args:
            white_mat_straight_frame (np.ndarray): White-mat test frame fixture.
            dark_mat_straight_frame (np.ndarray): Dark-mat test frame fixture.

        Returns:
            None.
        """
        pipeline = ColorAgnosticVisionPipeline()

        res_white = pipeline.process(white_mat_straight_frame)
        assert res_white.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
        assert res_white.tracking.detected is True
        assert abs(res_white.slope.lateral_error) < 0.12
        assert abs(res_white.slope.curvature) < 0.15

        pipeline.reset()
        res_dark = pipeline.process(dark_mat_straight_frame)
        assert res_dark.detected_polarity == settings.POLARITY_LIGHT_ON_DARK
        assert res_dark.tracking.detected is True
        assert abs(res_dark.slope.lateral_error) < 0.12
        assert abs(res_dark.slope.curvature) < 0.15

    @pytest.mark.parametrize(
        ("road_luma", "line_luma"),
        [(215, 20), (38, 235)],
        ids=["white_mat", "dark_mat"],
    )
    def test_curves_tracked_with_correct_sign_on_both_track_colors(
        self,
        frame_factory: Callable[..., np.ndarray],
        road_luma: int,
        line_luma: int,
    ) -> None:
        """Verify left and right turns yield matching signed curvature on light and dark mats.

        Description:
            Runs left-curving and right-curving synthetic tracks on both white
            and dark mats to prove color-agnostic directional consistency.

        Args:
            frame_factory (Callable[..., np.ndarray]): Frame generator fixture.
            road_luma (int): Road surface brightness.
            line_luma (int): Lane marking brightness.

        Returns:
            None.
        """
        left_frame = frame_factory(
            road_luma=road_luma,
            line_luma=line_luma,
            curve_shift_px=-145.0,
        )
        right_frame = frame_factory(
            road_luma=road_luma,
            line_luma=line_luma,
            curve_shift_px=145.0,
        )

        pipe_left = ColorAgnosticVisionPipeline()
        res_left = pipe_left.process(left_frame)
        assert res_left.tracking.detected is True
        assert res_left.slope.curvature < -0.05
        assert res_left.slope.lateral_error < 0.0

        pipe_right = ColorAgnosticVisionPipeline()
        res_right = pipe_right.process(right_frame)
        assert res_right.tracking.detected is True
        assert res_right.slope.curvature > 0.05
        assert res_right.slope.lateral_error > 0.0

    def test_adjacent_lane_and_background_clutter_do_not_hijack_tracking(
        self,
        frame_factory: Callable[..., np.ndarray],
    ) -> None:
        """Verify upper classroom clutter and a neighboring left lane are rejected.

        Description:
            Adds heavy background clutter above the horizon and a bold
            neighboring track line on the far left; confirms lane center stays
            centered on the car's active lane.

        Args:
            frame_factory (Callable[..., np.ndarray]): Frame generator fixture.

        Returns:
            None.
        """
        frame = frame_factory(
            road_luma=215,
            line_luma=20,
            curve_shift_px=0.0,
            include_clutter=True,
            include_adjacent_lane=True,
        )
        pipeline = ColorAgnosticVisionPipeline()
        result = pipeline.process(frame)
        assert result.tracking.detected is True
        assert abs(result.slope.lateral_error) < 0.12

    def test_single_border_hairpin_occlusion_still_tracks_lane(
        self,
        frame_factory: Callable[..., np.ndarray],
    ) -> None:
        """Verify missing right border during a hairpin still locks onto the lane.

        Description:
            Drops the right lane border completely during a left bend and
            verifies the bottom-up tracker infers a valid left-curving center.

        Args:
            frame_factory (Callable[..., np.ndarray]): Frame generator fixture.

        Returns:
            None.
        """
        frame = frame_factory(
            road_luma=215,
            line_luma=20,
            curve_shift_px=-120.0,
            drop_right_border=True,
        )
        pipeline = ColorAgnosticVisionPipeline()
        result = pipeline.process(frame)
        assert result.tracking.detected is True
        assert result.slope.curvature < 0.0

    def test_turn_memory_fallback_preserves_turn_direction_when_occluded(
        self,
        frame_factory: Callable[..., np.ndarray],
    ) -> None:
        """Verify blank/occluded frame after a turn uses decaying turn memory.

        Description:
            Locks onto a sharp right turn and then feeds a featureless blank
            road frame; confirms ``using_turn_memory=True`` and steering error
            remains rightward rather than snapping straight to 0.0.

        Args:
            frame_factory (Callable[..., np.ndarray]): Frame generator fixture.

        Returns:
            None.
        """
        pipeline = ColorAgnosticVisionPipeline()
        turn_frame = frame_factory(
            road_luma=215,
            line_luma=20,
            curve_shift_px=150.0,
            bottom_offset_px=35.0,
        )
        res_turn = pipeline.process(turn_frame)
        assert res_turn.tracking.detected is True
        assert res_turn.slope.lateral_error > 0.05

        blank_frame = np.full_like(turn_frame, 215)
        res_mem = pipeline.process(blank_frame)
        assert res_mem.tracking.detected is False
        assert res_mem.tracking.using_turn_memory is True
        assert res_mem.slope.lateral_error > 0.0

    def test_manual_polarity_override_is_respected(
        self,
        white_mat_straight_frame: np.ndarray,
    ) -> None:
        """Verify explicit manual polarity profile setting overrides AUTO detection.

        Description:
            Configures ``LIGHT_LINES_ON_DARK_ROAD`` manually on a light frame
            and verifies the pipeline honors the manual setting.

        Args:
            white_mat_straight_frame (np.ndarray): White-mat frame fixture.

        Returns:
            None.
        """
        profile = TunableProfile(polarity_mode=settings.POLARITY_LIGHT_ON_DARK)
        pipeline = ColorAgnosticVisionPipeline(profile=profile)
        result = pipeline.process(white_mat_straight_frame)
        assert result.detected_polarity == settings.POLARITY_LIGHT_ON_DARK
        assert result.polarity_setting == settings.POLARITY_LIGHT_ON_DARK

    def test_empty_frame_raises_value_error(self) -> None:
        """Verify empty image input raises ValueError explicitly.

        Description:
            Guards against accidental None or zero-sized frames from cameras.

        Args:
            None.

        Returns:
            None.
        """
        pipeline = ColorAgnosticVisionPipeline()
        with pytest.raises(ValueError):
            pipeline.process(np.array([], dtype=np.uint8))

    def test_near_field_focus_rejects_far_field_false_curve_and_is_fast(
        self,
        frame_factory: Callable[..., np.ndarray],
    ) -> None:
        """Verify top far-field false markings are masked out and vision runs fast.

        Description:
            Paints a strong distracting diagonal curve across the upper far-field
            band of a straight white-mat frame, verifies near-field tracking stays
            tightly centered (``|lateral_error| < 0.12``), and confirms fast
            working-width processing latency (``< 25 ms`` even under CI load).

        Args:
            frame_factory (Callable[..., np.ndarray]): Frame generator fixture.

        Returns:
            None.
        """

        frame = frame_factory(road_luma=215, line_luma=20, curve_shift_px=0.0)
        h, w = frame.shape[:2]
        roi_y0 = int(round(h * settings.DEFAULT_ROI_TOP_RATIO))
        far_band_h = max(4, int(round((h - roi_y0) * settings.FAR_FIELD_IGNORE_TOP_RATIO)))
        # Draw bold fake diagonal loop strictly inside the ignored far-field top band
        cv2.line(
            frame,
            (int(w * 0.65), roi_y0 + 2),
            (int(w * 0.95), roi_y0 + far_band_h - 1),
            (15, 15, 15),
            12,
        )

        pipeline = ColorAgnosticVisionPipeline()
        # Warm-up pass followed by timed pass
        _ = pipeline.process(frame)
        result = pipeline.process(frame)
        assert result.tracking.detected is True
        assert abs(result.slope.lateral_error) < 0.12
        assert abs(result.slope.near_lateral_error) < 0.12
        assert result.processing_ms < 25.0

    @pytest.mark.parametrize(
        ("road_luma", "line_luma", "floor_luma"),
        [(220, 20, 75), (38, 238, 165)],
        ids=["white_mat", "dark_asphalt"],
    )
    def test_dashed_vs_solid_classification_and_border_rejection(
        self,
        road_luma: int,
        line_luma: int,
        floor_luma: int,
    ) -> None:
        """Verify center dashes are separated from solid borders and edges push target inward.

        Description:
            Constructs color-agnostic frames with off-track floor outside the
            mat on both White Mat and Dark Asphalt themes:
              1. Centered car: ``dashed_points`` lock strictly onto center dashes.
              2. Car sitting on the LEFT solid border: tracker rejects the solid
                 border as center and shifts trajectory INWARD to the RIGHT.
              3. Car sitting on the RIGHT solid border: tracker rejects the solid
                 border as center and shifts trajectory INWARD to the LEFT.

        Args:
            road_luma (int): Road mat surface intensity.
            line_luma (int): Lane marking intensity.
            floor_luma (int): Surrounding off-track floor intensity.

        Returns:
            None.
        """

        def _make_mat_frame(shift_px: float) -> np.ndarray:
            """Render a synthetic mat frame with off-track floor outside both borders.

            Description:
                Shifts the entire lane horizontally by ``shift_px`` so tests can
                position either solid border directly at image center.

            Args:
                shift_px (float): Horizontal displacement of lane center in pixels.

            Returns:
                np.ndarray: 640x480 synthetic BGR frame.
            """
            w, h = 640, 480
            horizon_y = h // 2
            img = np.full((h, w, 3), 130, dtype=np.uint8)
            img[horizon_y:, :] = (floor_luma, floor_luma, floor_luma)

            ys = np.linspace(h - 1, horizon_y + 10, 60)
            cx0 = w * 0.5 + shift_px
            mat_left = []
            mat_right = []
            left_pts = []
            right_pts = []
            center_pts = []
            for idx, yv in enumerate(ys):
                t = float(idx) / 59.0
                hw = (w * 0.32) * (1.0 - t) + (w * 0.14) * t
                margin = 26.0 * (1.0 - 0.5 * t)
                yi = int(round(yv))
                mat_left.append((int(round(cx0 - hw - margin)), yi))
                mat_right.append((int(round(cx0 + hw + margin)), yi))
                left_pts.append((int(round(cx0 - hw)), yi))
                right_pts.append((int(round(cx0 + hw)), yi))
                center_pts.append((int(round(cx0)), yi))

            poly = np.array(mat_left + list(reversed(mat_right)), dtype=np.int32)
            cv2.fillPoly(img, [poly], (road_luma, road_luma, road_luma))

            col = (line_luma, line_luma, line_luma)
            cv2.polylines(img, [np.array(left_pts, dtype=np.int32)], False, col, 7, cv2.LINE_AA)
            cv2.polylines(img, [np.array(right_pts, dtype=np.int32)], False, col, 7, cv2.LINE_AA)
            for s in range(0, len(center_pts) - 4, 9):
                seg = np.array(center_pts[s : s + 4], dtype=np.int32)
                cv2.polylines(img, [seg], False, col, 8, cv2.LINE_AA)
            return img

        # 1. Centered: dashed_points stay strictly near center (never on outer borders)
        pipe_center = ColorAgnosticVisionPipeline()
        res_center = pipe_center.process(_make_mat_frame(0.0))
        assert res_center.tracking.detected is True
        assert len(res_center.tracking.dashed_points) >= 1
        assert all(abs(px - 320) < 55 for px, _ in res_center.tracking.dashed_points)

        # 2. Car sitting right on the LEFT solid border (lane shifted right by +180 px):
        #    Must NOT ride the border; yellow target shifts RIGHT (+lateral_error)
        pipe_left = ColorAgnosticVisionPipeline()
        res_left = pipe_left.process(_make_mat_frame(+180.0))
        assert res_left.tracking.detected is True
        assert res_left.slope.lateral_error > 0.12

        # 3. Car sitting right on the RIGHT solid border (lane shifted left by -180 px):
        #    Must NOT ride the border; yellow target shifts LEFT (-lateral_error)
        pipe_right = ColorAgnosticVisionPipeline()
        res_right = pipe_right.process(_make_mat_frame(-180.0))
        assert res_right.tracking.detected is True
        assert res_right.slope.lateral_error < -0.12

    @pytest.mark.parametrize(
        ("road_luma", "line_luma"),
        [(220, 20), (38, 235)],
        ids=["white_mat", "dark_mat"],
    )
    def test_pure_dashed_detector_rejects_borders_horizontal_edges_and_floor_grout(
        self,
        frame_factory: Callable[..., np.ndarray],
        road_luma: int,
        line_luma: int,
    ) -> None:
        """Verify pure dashed-line tracker ignores solid borders and bare floor grout lines.

        Description:
            Checks that (1) on light and dark mats with bold borders and a
            horizontal mat edge, ``left_boundary``/``right_boundary`` remain
            empty (no fake border hallucination) while chained ``dashed_points``
            lock cleanly onto real center dashes, and (2) on a bare tiled floor
            with a long solid tile grout line, the detector refuses to lock.

        Args:
            frame_factory (Callable[..., np.ndarray]): Frame generator fixture.
            road_luma (int): Road mat surface intensity.
            line_luma (int): Lane marking intensity.

        Returns:
            None.
        """

        frame = frame_factory(road_luma=road_luma, line_luma=line_luma, curve_shift_px=0.0)
        # Add a bold horizontal mat edge across the upper ROI
        cv2.line(frame, (0, 275), (639, 275), (line_luma, line_luma, line_luma), 10)
        pipe = ColorAgnosticVisionPipeline()
        res = pipe.process(frame)
        assert res.tracking.detected is True
        assert res.tracking.left_boundary == []
        assert res.tracking.right_boundary == []
        assert len(res.tracking.dashed_points) >= 2
        assert all(abs(px - 320) < 40 for px, _ in res.tracking.dashed_points)

        # Bare tiled floor with a single long diagonal grout line (no dashes!) -> NO LOCK
        tile_floor = np.full((480, 640, 3), 185, dtype=np.uint8)
        cv2.line(tile_floor, (120, 479), (290, 240), (65, 65, 65), 6)
        pipe_floor = ColorAgnosticVisionPipeline()
        res_floor = pipe_floor.process(tile_floor)
        assert res_floor.tracking.detected is False
        assert res_floor.tracking.dashed_points == []

    def test_shaded_white_mat_auto_polarity_stays_dark_on_light(
        self,
        frame_factory: Callable[..., np.ndarray],
    ) -> None:
        """Verify dimly lit white mat stays DARK_ON_LIGHT while dark asphalt stays LIGHT_ON_DARK.

        input: frame_factory (Callable[..., np.ndarray])
        output: None
        """
        shaded_white = frame_factory(road_luma=112, line_luma=28, curve_shift_px=0.0)
        dark_asphalt = frame_factory(road_luma=55, line_luma=230, curve_shift_px=0.0)
        pipe_w = ColorAgnosticVisionPipeline()
        res_w = pipe_w.process(shaded_white)
        assert res_w.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
        assert res_w.tracking.detected is True

        pipe_d = ColorAgnosticVisionPipeline()
        res_d = pipe_d.process(dark_asphalt)
        assert res_d.detected_polarity == settings.POLARITY_LIGHT_ON_DARK
        assert res_d.tracking.detected is True

    def test_multi_zone_bend_anticipation_and_temporal_outlier_gate(self) -> None:
        """Verify multi-zone bend_metric anticipation, outlier gating, and dt confidence decay.

        input: none
        output: None
        """

        # Straight near zone (x=320) with sharp upcoming right bend in far preview zone (x=470)
        pts_bend = [(320, 455), (322, 415), (345, 365), (410, 315), (475, 280)]
        trk = LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=0.95,
            center_points=pts_bend,
            dashed_points=pts_bend,
        )
        slope = SlopeAnalyzer.analyze(
            tracking=trk,
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
        )
        assert abs(slope.near_lateral_error) < 0.08
        assert slope.far_lateral_error > 0.35
        assert slope.bend_metric > 0.30
        assert slope.near_zone_detected and slope.far_zone_detected

        # TemporalLaneFilter: reject 1-frame lateral jump outlier, then re-lock after N persistent frames
        filt = TemporalLaneFilter()
        calm_slope = SlopeAnalysis(
            segments=[],
            near_slope=0.0,
            far_slope=0.0,
            curvature=0.0,
            lateral_error=0.02,
            target_point=(320, 380),
            near_lateral_error=0.02,
            far_lateral_error=0.02,
            bend_metric=0.0,
            near_zone_detected=True,
            far_zone_detected=True,
        )
        t0, s0 = filt.update(trk, calm_slope, dt=0.033)
        assert t0.confidence > 0.85 and not s0.outlier_rejected

        jump_slope = SlopeAnalysis(
            segments=[],
            near_slope=0.0,
            far_slope=0.0,
            curvature=0.0,
            lateral_error=0.75,
            target_point=(520, 380),
            near_lateral_error=0.75,
            far_lateral_error=0.75,
            bend_metric=0.2,
            near_zone_detected=True,
            far_zone_detected=True,
        )
        _, s_rej = filt.update(trk, jump_slope, dt=0.033)
        assert s_rej.outlier_rejected is True
        assert abs(s_rej.lateral_error - 0.02) < 0.05

        # Persistent frames allow re-lock cleanly
        for _ in range(settings.OUTLIER_RELOCK_CONSECUTIVE_FRAMES):
            _, s_relock = filt.update(trk, jump_slope, dt=0.033)
        assert s_relock.outlier_rejected is False
        assert s_relock.lateral_error > 0.25

        # Missed frames smoothly decay confidence and stop extrapolating velocity past hold timeout
        missed_trk = LaneTrackingResult(
            detected=False,
            using_turn_memory=False,
            confidence=0.0,
            center_points=[],
            dashed_points=[],
        )
        t_miss1, s_miss1 = filt.update(missed_trk, calm_slope, dt=0.10)
        t_miss2, s_miss2 = filt.update(missed_trk, calm_slope, dt=0.20)
        assert t_miss2.confidence < t_miss1.confidence < t0.confidence
        assert s_miss2.missed_time_sec > settings.BLIND_VELOCITY_HOLD_MAX_SEC
        val_after_timeout = s_miss2.near_lateral_error
        _, s_miss3 = filt.update(missed_trk, calm_slope, dt=0.20)
        assert s_miss3.near_lateral_error == pytest.approx(val_after_timeout)


class TestTeslaOverlayRenderer:
    """Verifies Tesla-style AR overlay rendering and bright yellow centerline.

    Description:
        Ensures rendered overlays preserve dimensions, do not mutate source
        frames, and visibly draw the bright YELLOW center trajectory.
    """

    def test_renderer_draws_yellow_center_line_without_mutating_input(
        self,
        white_mat_straight_frame: np.ndarray,
    ) -> None:
        """Verify renderer outputs valid overlay containing bright yellow centerline pixels.

        Description:
            Processes a frame, renders the AR overlay with horizon and debug
            mask enabled, confirms input immutability, and checks that bright
            yellow BGR pixels appear in the rendered image.

        Args:
            white_mat_straight_frame (np.ndarray): White-mat frame fixture.

        Returns:
            None.
        """
        original_copy = white_mat_straight_frame.copy()
        pipeline = ColorAgnosticVisionPipeline()
        vision = pipeline.process(white_mat_straight_frame)

        renderer = TeslaOverlayRenderer()
        overlay = renderer.render(
            frame_bgr=white_mat_straight_frame,
            vision=vision,
            wheel_pct=55.0,
            speed_pct=70.0,
            fps=30.0,
            mode=settings.MODE_AUTONOMOUS,
            show_horizon=True,
            show_debug_mask=True,
        )

        assert overlay.shape == white_mat_straight_frame.shape
        assert np.array_equal(white_mat_straight_frame, original_copy)
        # Verify bright yellow pixels (B<25, G>200, R>220) exist on the overlay
        yellow_mask = (
            (overlay[:, :, 0] < 25)
            & (overlay[:, :, 1] > 200)
            & (overlay[:, :, 2] > 220)
        )
        assert int(np.count_nonzero(yellow_mask)) > 150

    def test_ground_plane_projector_maps_pixels_to_flat_ground_and_preserves_slope_signs(
        self,
    ) -> None:
        """Verify GroundPlaneProjector homography maps pixels accurately and removes perspective bias.

        input: none
        output: None
        """

        proj = GroundPlaneProjector(frame_width=640, frame_height=480, roi_y_start=264)
        assert proj.homography_matrix.shape == (3, 3)

        # Center pixels map to X_lat ~ 0 and monotonically increasing forward distance Y_fwd
        x_near, z_near = proj.project_point(320.0, 450.0)
        x_far, z_far = proj.project_point(320.0, 300.0)
        assert abs(x_near) < 1e-3 and abs(x_far) < 1e-3
        assert z_far > z_near > 0.0

        # Left pixel maps negative X_lat; right pixel maps positive X_lat
        x_left, _ = proj.project_point(220.0, 400.0)
        x_right, _ = proj.project_point(420.0, 400.0)
        assert x_left < 0.0 < x_right

        # Constant +0.25m offset converging toward vanishing point projects to constant +0.25m X
        vh = 480.0 * settings.GROUND_HORIZON_RATIO
        pts = [(320.0 + (0.25 / settings.SIM_CAMERA_HEIGHT_M) * (y - vh), float(y)) for y in (455, 385, 315)]
        mapped = proj.project_points(pts)
        for x_m, _ in mapped:
            assert x_m == pytest.approx(0.25, abs=0.02)

    def test_game_style_checkpoint_hud_renders_circles_and_debug_only_rejected_borders(
        self,
        white_mat_straight_frame: np.ndarray,
    ) -> None:
        """Verify glowing checkpoint circles render and rejected borders appear only in debug mode.

        input: white_mat_straight_frame (np.ndarray)
        output: None
        """
        pipeline = ColorAgnosticVisionPipeline()
        vision = pipeline.process(white_mat_straight_frame)
        assert len(vision.tracking.dashed_points) >= 2
        assert len(vision.tracking.rejected_border_contours) >= 1

        renderer = TeslaOverlayRenderer()
        clean_ovl = renderer.render(
            frame_bgr=white_mat_straight_frame,
            vision=vision,
            wheel_pct=50.0,
            speed_pct=75.0,
            show_debug_mask=False,
            upcoming_turn_label="RIGHT",
            turn_memory_active=True,
        )
        debug_ovl = renderer.render(
            frame_bgr=white_mat_straight_frame,
            vision=vision,
            wheel_pct=50.0,
            speed_pct=75.0,
            show_debug_mask=True,
            upcoming_turn_label="RIGHT",
            turn_memory_active=True,
        )
        assert clean_ovl.shape == white_mat_straight_frame.shape
        assert not np.array_equal(clean_ovl, debug_ovl)

    def test_handwritten_hash2_clutter_and_faint_floor_smudges_are_rejected(
        self,
        white_mat_straight_frame: np.ndarray,
    ) -> None:
        """Verify handwritten '#2' marks outside/near the lane and faint floor smudges are rejected.

        input: white_mat_straight_frame (np.ndarray)
        output: None
        """
        frame = white_mat_straight_frame.copy()
        # Draw handwritten '#2' clutter outside the left solid border AND near the upper-right
        cv2.putText(frame, "#2", (40, 390), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 3, cv2.LINE_AA)
        cv2.putText(frame, "#2", (515, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (18, 18, 18), 3, cv2.LINE_AA)

        pipeline = ColorAgnosticVisionPipeline()
        vision = pipeline.process(frame)
        assert vision.tracking.detected is True
        assert len(vision.tracking.dashed_points) >= 3
        # Every chained dash must remain tightly centered on the true lane (x ~ 320), never pulled to '#2'
        for px, _ in vision.tracking.dashed_points:
            assert abs(px - 320) < 35

        # Bare gray hallway floor with low-contrast dust smudges (contrast ~ 18 < 32) -> MUST NOT lock
        bare_floor = np.full((480, 640, 3), 148, dtype=np.uint8)
        cv2.rectangle(bare_floor, (305, 420), (335, 445), (130, 130, 130), -1)
        cv2.rectangle(bare_floor, (310, 365), (330, 385), (128, 128, 128), -1)
        pipeline_floor = ColorAgnosticVisionPipeline()
        res_floor = pipeline_floor.process(bare_floor)
        assert res_floor.tracking.detected is False
        assert len(res_floor.tracking.dashed_points) == 0

    @pytest.mark.parametrize("is_dark", [False, True], ids=["white_mat", "dark_mat"])
    def test_road_boundary_observer_detects_solid_borders_without_corrupting_dashes(
        self,
        white_mat_straight_frame: np.ndarray,
        dark_mat_straight_frame: np.ndarray,
        is_dark: bool,
    ) -> None:
        """Verify RoadBoundaryObserver detects solid outer borders on both mat polarities without pulling dashes.

        input: white_mat_straight_frame (np.ndarray), dark_mat_straight_frame (np.ndarray), is_dark (bool)
        output: None
        """
        frame = dark_mat_straight_frame if is_dark else white_mat_straight_frame
        pipeline = ColorAgnosticVisionPipeline()
        vision = pipeline.process(frame)

        assert vision.dashed_valid is True
        assert vision.boundary_visible is True
        assert vision.boundary_side in (settings.BOUNDARY_SIDE_LEFT, settings.BOUNDARY_SIDE_RIGHT)
        assert 0.0 <= vision.boundary_margin <= 1.0
        assert len(vision.boundary.guardrail_polylines) >= 1
        # Separation invariant: center dashes must remain locked near frame center (never pulled to border)
        for px, _ in vision.tracking.dashed_points:
            assert abs(px - 320) < 25

    def test_track_setup_horizon_cutoff_estimator_computes_valid_ratio(
        self,
        white_mat_straight_frame: np.ndarray,
    ) -> None:
        """Verify scripts/track_setup.py horizon estimator returns a valid row y and clamped ratio.

        input: white_mat_straight_frame (np.ndarray)
        output: None
        """

        res = estimate_horizon_cutoff_from_frames([white_mat_straight_frame, white_mat_straight_frame])
        assert res.frames_analyzed == 2
        assert res.frame_height == white_mat_straight_frame.shape[0]
        assert settings.MIN_ROI_TOP_RATIO <= res.roi_horizon_ratio <= settings.MAX_ROI_TOP_RATIO
        assert 0 < res.cutoff_row_y < res.frame_height
        assert res.dash_samples >= 2

    @pytest.mark.parametrize("is_dark", [False, True], ids=["white_mat", "dark_asphalt"])
    def test_opaque_solid_wall_occludes_all_dashes_beyond_border(
        self,
        is_dark: bool,
    ) -> None:
        """Verify solid border acts as an opaque wall erasing all fake dashes located beyond/above it.

        input: is_dark (bool) selecting White Mat or Dark Asphalt synthetic track
        output: None
        """
        road_bgr = (42, 42, 42) if is_dark else (228, 228, 228)
        line_bgr = (242, 242, 242) if is_dark else (18, 18, 18)
        frame = np.full((480, 640, 3), road_bgr, dtype=np.uint8)
        # Classroom header above horizon
        frame[:250, :] = (110, 108, 105)
        # Solid front-crossing hairpin wall across the road at y=395..407
        cv2.line(frame, (30, 405), (610, 392), line_bgr, 12)
        # Fake dashes placed BEYOND/ABOVE the solid wall (must be 100% erased by drivable_corridor_mask!)
        for dy in (355, 322, 294):
            cv2.rectangle(frame, (312, dy - 10), (328, dy + 10), line_bgr, -1)

        pipeline = ColorAgnosticVisionPipeline()
        vision = pipeline.process(frame)

        assert vision.boundary_visible is True
        assert vision.drivable_corridor_mask is not None
        assert vision.front_wall_distance_norm < 0.70
        assert vision.near_dashed_valid is False
        assert len(vision.tracking.dashed_points) == 0

    def test_near_pid_gate_rejects_far_only_dashes_and_activates_wall_follow(self) -> None:
        """Verify far-only dashes outside Near-PID zone are rejected and trigger BOUNDARY_GUIDED_TURN.

        input: none
        output: None
        """

        frame = np.full((480, 640, 3), (228, 228, 228), dtype=np.uint8)
        frame[:250, :] = (115, 112, 108)
        # Clear solid left and right outer road borders in the lower ROI
        cv2.line(frame, (95, 479), (195, 275), (20, 20, 20), 10)
        cv2.line(frame, (545, 479), (445, 275), (20, 20, 20), 10)
        # Place dashes ONLY in the far upper ROI (y=282..330, strictly above bottom 54% Near-PID zone y>=363)
        cv2.rectangle(frame, (360, 286), (374, 304), (20, 20, 20), -1)
        cv2.rectangle(frame, (375, 318), (389, 336), (20, 20, 20), -1)

        pipeline = ColorAgnosticVisionPipeline()
        vision = pipeline.process(frame)
        assert vision.near_dashed_valid is False
        assert len(vision.tracking.dashed_points) == 0
        assert vision.boundary_visible is True

        autopilot = AutopilotController(initial_mode=settings.MODE_AUTONOMOUS)
        cmd = autopilot.compute_command(vision, dt=0.033)
        assert cmd.control_tier == settings.CONTROL_TIER_BOUNDARY_TURN
        assert cmd.allow_reverse is False
        assert cmd.speed_pct > 0.0

    def test_full_vision_with_wall_occlusion_runs_under_20ms_on_640x360(self) -> None:
        """Verify full vision pipeline including wall occlusion mask runs under 20 ms on 640x360 frames.

        input: none
        output: None
        """

        frame = np.full((360, 640, 3), (225, 225, 225), dtype=np.uint8)
        frame[:185, :] = (110, 108, 106)
        cv2.line(frame, (125, 359), (210, 195), (20, 20, 20), 8)
        cv2.line(frame, (515, 359), (430, 195), (20, 20, 20), 8)
        for dy in (220, 265, 315):
            cv2.rectangle(frame, (313, dy), (327, dy + 22), (20, 20, 20), -1)

        pipeline = ColorAgnosticVisionPipeline()
        # Warmup frame
        pipeline.process(frame, dt=settings.SIM_DT_SEC)

        t0 = time.perf_counter()
        n_frames = 25
        for _ in range(n_frames):
            res = pipeline.process(frame, dt=settings.SIM_DT_SEC)
            assert res.boundary_visible is True
            assert res.near_dashed_valid is True
        mean_ms = ((time.perf_counter() - t0) * settings.MS_PER_SECOND) / float(n_frames)
        assert mean_ms < 20.0

    @pytest.mark.parametrize(
        "ink_bgr",
        [(215, 130, 35), (45, 70, 225)],
        ids=["bright_blue_ink", "bright_red_ink"],
    )
    def test_color_agnostic_saturation_channel_detects_colored_marker_lines(
        self,
        ink_bgr: tuple[int, int, int],
    ) -> None:
        """Verify saturation-deviation fusion detects bright colored ink dashes on a white mat.

        input: ink_bgr (tuple[int, int, int]) bright colored marker BGR color
        output: None
        """
        # White mat (luma ~ 225) with high-saturation colored marker whose grayscale luma is high (~140..170)
        frame = np.full((480, 640, 3), (228, 228, 228), dtype=np.uint8)
        frame[:240, :] = (115, 112, 110)
        cv2.line(frame, (110, 479), (205, 255), ink_bgr, 10)
        cv2.line(frame, (530, 479), (435, 255), ink_bgr, 10)
        for dy in (285, 340, 405):
            cv2.rectangle(frame, (312, dy), (328, dy + 28), ink_bgr, -1)

        pipeline = ColorAgnosticVisionPipeline()
        vision = pipeline.process(frame)
        assert vision.near_dashed_valid is True
        assert len(vision.tracking.dashed_points) >= 2
        for px, _ in vision.tracking.dashed_points:
            assert abs(px - 320) < 30

    def test_collinear_glare_broken_solid_border_merges_and_blocks_beyond_wall(self) -> None:
        """Verify a glare-fractured outer solid border bridges collinearly into one opaque wall.

        input: none
        output: None
        """
        frame = np.full((480, 640, 3), (228, 228, 228), dtype=np.uint8)
        frame[:250, :] = (112, 110, 108)
        # Solid front-crossing wall broken in the middle by a 16px bright glare patch
        cv2.line(frame, (20, 405), (292, 400), (20, 20, 20), 12)
        cv2.line(frame, (318, 400), (620, 395), (20, 20, 20), 12)
        # Fake dashes placed directly above the glare gap beyond the wall
        for dy in (350, 315, 285):
            cv2.rectangle(frame, (298, dy - 9), (314, dy + 9), (20, 20, 20), -1)

        pipeline = ColorAgnosticVisionPipeline()
        vision = pipeline.process(frame)
        assert vision.boundary_visible is True
        assert vision.near_dashed_valid is False
        assert len(vision.tracking.dashed_points) == 0

    def test_thin_foreshortened_horizontal_corner_border_blocks_beyond_wall_clutter(self) -> None:
        """Verify thin 3px horizontal corner solid borders survive preprocessing and block beyond-wall clutter.

        input: none
        output: None
        """
        frame = np.full((720, 1280, 3), (225, 225, 225), dtype=np.uint8)
        frame[:390, :] = (115, 112, 110)
        # Thin foreshortened horizontal solid border (4px tall in 720p -> ~1px tall at 320px width)
        cv2.line(frame, (80, 560), (1200, 558), (22, 22, 22), 4)
        # Fake dashes / '#2' clutter placed above the thin horizontal wall
        for dy in (510, 470, 435):
            cv2.rectangle(frame, (620, dy - 10), (655, dy + 10), (20, 20, 20), -1)

        pipeline = ColorAgnosticVisionPipeline()
        pipeline.configure_source_roi(is_live_rc=True)
        vision = pipeline.process(frame)
        assert vision.boundary_visible is True
        assert vision.near_dashed_valid is False
        assert len(vision.tracking.dashed_points) == 0

    def test_configure_source_roi_lowers_red_horizon_for_live_rc_camera(self) -> None:
        """Verify Live RC mode automatically lowers the red ROI horizon below classroom clutter.

        input: none
        output: None
        """
        frame = np.full((720, 1280, 3), (225, 225, 225), dtype=np.uint8)
        pipeline = ColorAgnosticVisionPipeline()
        sim_ratio = pipeline.configure_source_roi(is_live_rc=False)
        vis_sim = pipeline.process(frame)
        live_ratio = pipeline.configure_source_roi(is_live_rc=True)
        vis_live = pipeline.process(frame)
        assert sim_ratio == pytest.approx(settings.DEFAULT_SIM_ROI_TOP_RATIO)
        assert live_ratio == pytest.approx(settings.DEFAULT_REAL_ROI_TOP_RATIO)
        assert live_ratio != sim_ratio
        assert vis_sim.roi_y_start == int(round(720 * settings.DEFAULT_SIM_ROI_TOP_RATIO))
        assert vis_live.roi_y_start == int(round(720 * settings.DEFAULT_REAL_CAR_ROI_TOP_RATIO))

    def test_fail_closed_road_isolation_and_warm_floor_hue_rejection(self) -> None:
        """Verify _isolate_road_surface fails closed when off-mat and warm beige/wood hues never enter markings.

        input: none
        output: None
        """

        pre = ColorAgnosticPreprocessor()
        # 1. Fail-closed surface isolation when bottom anchor is disjoint from road luminance
        roi_h, roi_w = 180, 640
        off_mat_gray = np.full((roi_h, roi_w), 20, dtype=np.uint8)
        # Road luminance target 220 -> zero pixels match tolerance -> MUST return empty zero mask (not 255!)
        road_mask = pre._isolate_road_surface(off_mat_gray, road_luma=220.0, road_mad=4.0)
        assert int(np.count_nonzero(road_mask)) == 0

        # 2. Warm wooden/beige floor with dark wood seams (BGR for warm beige ~ (110, 165, 200), H~16 in OpenCV HSV)
        warm_wood = np.full((480, 640, 3), (110, 165, 200), dtype=np.uint8)
        warm_wood[:240, :] = (100, 105, 110)
        # Draw dash-like dark wood knots/strokes on the warm wood floor
        for dy in (290, 345, 405):
            cv2.rectangle(warm_wood, (312, dy), (328, dy + 24), (45, 75, 105), -1)
        out = pre.process(warm_wood, compute_edges=False)
        sat_mask = pre._compute_saturation_deviation_mask(out.roi_hsv, out.roi_gray, out.road_luminance)
        assert int(np.count_nonzero(sat_mask)) == 0

        # Full pipeline rejects warm beige/wooden floor via polarity-aware mat surface validator
        pipeline = ColorAgnosticVisionPipeline()
        vis_wood = pipeline.process(warm_wood)
        assert vis_wood.tracking.detected is False
        assert vis_wood.near_dashed_valid is False

    def test_polarity_aware_mat_surface_validator_light_and_dark_mats(self) -> None:
        """Verify mat surface validator accepts neutral white and dark mats while rejecting warm floor clutter.

        input: none
        output: None
        """

        # Neutral white mat HSV (H=95, S=8, V=175) -> valid DARK_ON_LIGHT
        white_hsv = np.full((180, 640, 3), (95, 8, 175), dtype=np.uint8)
        assert BottomUpLaneTracker._validate_mat_surface(
            roi_hsv=white_hsv,
            polarity=settings.POLARITY_DARK_ON_LIGHT,
            work_points=[(320.0, 140.0), (320.0, 90.0)],
            roi_w=640,
            lane_width_ratio=0.68,
        ) is True

        # Warm beige wood HSV (H=18, S=95, V=175) -> rejected DARK_ON_LIGHT
        warm_hsv = np.full((180, 640, 3), (18, 95, 175), dtype=np.uint8)
        assert BottomUpLaneTracker._validate_mat_surface(
            roi_hsv=warm_hsv,
            polarity=settings.POLARITY_DARK_ON_LIGHT,
            work_points=[(320.0, 140.0), (320.0, 90.0)],
            roi_w=640,
            lane_width_ratio=0.68,
        ) is False

        # Neutral dark asphalt HSV (H=100, S=15, V=45) -> valid LIGHT_ON_DARK
        dark_hsv = np.full((180, 640, 3), (100, 15, 45), dtype=np.uint8)
        assert BottomUpLaneTracker._validate_mat_surface(
            roi_hsv=dark_hsv,
            polarity=settings.POLARITY_LIGHT_ON_DARK,
            work_points=[(320.0, 140.0), (320.0, 90.0)],
            roi_w=640,
            lane_width_ratio=0.68,
        ) is True

        # Saturated warm orange surface -> rejected LIGHT_ON_DARK
        bright_orange_hsv = np.full((180, 640, 3), (15, 160, 200), dtype=np.uint8)
        assert BottomUpLaneTracker._validate_mat_surface(
            roi_hsv=bright_orange_hsv,
            polarity=settings.POLARITY_LIGHT_ON_DARK,
            work_points=[(320.0, 140.0), (320.0, 90.0)],
            roi_w=640,
            lane_width_ratio=0.68,
        ) is False

    def test_dual_border_center_reconstruction_and_non_straightening_fallback(self) -> None:
        """Verify 3-line border fallback reconstructs center midpoint and turn-memory holds geometry without decaying to mid_x.

        input: none
        output: None
        """
        # 1. Dual solid borders with NO center dashes on valid white mat -> reconstructs center_points
        frame = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
        frame[:240, :] = (115, 112, 110)
        # Shifted lane slightly right (+40 px)
        cv2.line(frame, (150, 479), (235, 268), (20, 20, 20), 10)
        cv2.line(frame, (570, 479), (485, 268), (20, 20, 20), 10)

        pipeline = ColorAgnosticVisionPipeline()
        vis = pipeline.process(frame)
        assert vis.tracking.detected is True
        assert vis.tracking.reconstructed_from_borders is True
        assert len(vis.tracking.center_points) >= 2
        # Midpoint of (150, 570) is 360 (> 320 frame center)
        assert vis.tracking.center_points[0][0] > 340

        # 2. Non-straightening fallback holds committed center points unchanged across blind frames

        tracker = BottomUpLaneTracker()
        tracker._last_center_points = [(480, 440), (540, 360), (590, 290)]
        fb1 = tracker._build_turn_memory_fallback(frame_width=640)
        fb2 = tracker._build_turn_memory_fallback(frame_width=640)
        assert fb1.detected is False
        assert fb1.using_turn_memory is True
        assert fb1.center_points == [(480, 440), (540, 360), (590, 290)]
        assert fb2.center_points == [(480, 440), (540, 360), (590, 290)]

    def test_dynamic_lane_width_ema_adapts_to_narrower_and_wider_tracks(self) -> None:
        """Verify dynamic lane width EMA adapts cleanly downward on narrow tracks and upward on wide tracks.

        input: none
        output: None
        """
        def _make_track(half_bottom_px: int) -> np.ndarray:
            """Create synthetic white mat frame with specified bottom lane half-width in pixels.

            input: half_bottom_px (int)
            output: synthetic 640x480 BGR image
            """
            img = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
            img[:240, :] = (115, 112, 110)
            half_top = max(40, int(round(half_bottom_px * 0.55)))
            cv2.line(img, (320 - half_bottom_px, 479), (320 - half_top, 268), (20, 20, 20), 10)
            cv2.line(img, (320 + half_bottom_px, 479), (320 + half_top, 268), (20, 20, 20), 10)
            for dy in (290, 345, 405):
                cv2.rectangle(img, (313, dy), (327, dy + 24), (20, 20, 20), -1)
            return img

        narrow_frame = _make_track(120)
        wide_frame = _make_track(260)

        pipe_narrow = ColorAgnosticVisionPipeline()
        initial_w_m = pipe_narrow.estimated_lane_width_m
        for _ in range(10):
            res_n = pipe_narrow.process(narrow_frame)

        pipe_wide = ColorAgnosticVisionPipeline()
        for _ in range(10):
            res_w = pipe_wide.process(wide_frame)

        assert res_n.estimated_lane_width_ratio < res_w.estimated_lane_width_ratio
        assert res_n.estimated_lane_width_m < initial_w_m < res_w.estimated_lane_width_m

    def test_local_background_subtraction_ignores_table_shadow_and_erases_warm_floor(self) -> None:
        """Verify local boxFilter background subtraction ignores heavy mat shadows while locking centered dashes.

        input: none
        output: None
        """
        frame = np.full((480, 640, 3), (182, 180, 178), dtype=np.uint8)
        frame[:240, :] = (110, 108, 106)
        # Warm beige floor outside the track mat on left and right margins (BGR ~(110, 165, 200), high S)
        frame[240:, :75] = (110, 165, 200)
        frame[240:, 565:] = (110, 165, 200)
        # Heavy smooth table/leg shadow across the left third of the white mat (V=148 vs V=180 -> 32-luma shadow)
        for col in range(75, 270):
            blend = min(1.0, max(0.0, float(col - 220) / 50.0))
            val = int(round(148.0 + blend * (180.0 - 148.0)))
            frame[240:, col] = (val, val, val)
        # Crisp black outer solid borders and 3 centered dashes
        cv2.line(frame, (115, 479), (200, 268), (22, 22, 22), 10)
        cv2.line(frame, (525, 479), (440, 268), (22, 22, 22), 10)
        for dy in (295, 355, 420):
            cv2.rectangle(frame, (313, dy), (327, dy + 24), (22, 22, 22), -1)

        pipeline = ColorAgnosticVisionPipeline()
        vis = pipeline.process(frame)
        assert vis.near_dashed_valid is True
        assert len(vis.tracking.dashed_points) >= 2
        assert abs(vis.slope.lateral_error) < 0.15
        assert vis.boundary.left_border_x_norm is not None
        assert vis.boundary.right_border_x_norm is not None

    def test_erratic_phantom_border_rejected_and_distant_unchained_clutter_ignored(self) -> None:
        """Verify erratic non-road blobs never form crossing borders and unchained distant clutter is ignored.

        input: none
        output: None
        """

        frame = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
        frame[:240, :] = (115, 112, 110)
        # Clean left and right perspective borders
        cv2.line(frame, (105, 479), (195, 268), (20, 20, 20), 10)
        cv2.line(frame, (535, 479), (445, 268), (20, 20, 20), 10)
        # Genuine bottom-up centered dashes (near + chained far preview)
        for dy in (425, 365, 305):
            cv2.rectangle(frame, (313, dy), (327, dy + 22), (20, 20, 20), -1)
        # Distant isolated clutter blob far off to the right in upper ROI (not chained to track!)
        cv2.rectangle(frame, (575, 275), (605, 295), (20, 20, 20), -1)

        pipeline = ColorAgnosticVisionPipeline()
        pipeline.process(frame, dt=settings.SIM_DT_SEC, build_debug_mask=False)
        t0 = time.perf_counter()
        n_runs = 20
        vis = None
        for _ in range(n_runs):
            vis = pipeline.process(frame, dt=settings.SIM_DT_SEC, build_debug_mask=False)
        avg_ms = ((time.perf_counter() - t0) * settings.MS_PER_SECOND) / float(n_runs)

        assert vis is not None
        assert avg_ms < 15.0
        assert vis.near_dashed_valid is True
        assert len(vis.tracking.near_dashed_points) >= 1
        assert len(vis.tracking.far_preview_points) >= 1
        # Every tracked dash stays centered (distant clutter at x=590 completely ignored)
        for px, _ in vis.tracking.dashed_points:
            assert abs(px - 320) < 35
        # Borders never cross and stay smoothly ordered
        assert vis.boundary.left_border_x_norm is not None
        assert vis.boundary.right_border_x_norm is not None
        assert vis.boundary.left_border_x_norm < vis.boundary.right_border_x_norm

        # Erratic crumpled zig-zag stroke must be rejected by smoothness geometry gate

        zigzag_pts = [(100.0, 140.0), (145.0, 120.0), (95.0, 100.0), (150.0, 80.0), (105.0, 60.0)]
        dummy_road = np.full((160, 320), True, dtype=bool)
        assert RoadBoundaryObserver._is_valid_border_geometry(
            work_pts=zigzag_pts,
            bw=55,
            bh=80,
            roi_w=320,
            side=settings.BOUNDARY_SIDE_LEFT,
            slope_rad=0.1,
            left_road=0.1,
            right_road=0.9,
            is_thin_horiz_wall=False,
            road_bool=dummy_road,
            by=60,
            y1=140,
            bx=95,
            x1=150,
        ) is False

    def test_pink_mat_with_glare_gap_and_off_road_camel_sign_tracks_only_center_dashes(self) -> None:
        """Verify saturated pink mat isolation accepts pink surface, seals glare gap, and occludes off-road camel sign.

        input: none
        output: None
        """
        # Saturated Pink Track #4 foam mat (BGR=(185, 115, 235) -> OpenCV H~164, S~130, V~235)
        frame = np.full((480, 640, 3), (185, 115, 235), dtype=np.uint8)
        frame[:240, :] = (112, 110, 108)
        # Curved black solid left and right outer borders
        cv2.line(frame, (150, 479), (225, 265), (20, 20, 20), 12)
        cv2.line(frame, (515, 479), (435, 265), (20, 20, 20), 12)
        # Glossy white specular glare gap across the left black solid border
        cv2.rectangle(frame, (184, 360), (198, 372), (242, 240, 245), -1)
        # Triangular red/white/black camel warning sign placed on the pink board OUTSIDE the left border
        tri_pts = np.array([[45, 420], [115, 420], [80, 355]], dtype=np.int32)
        cv2.fillPoly(frame, [tri_pts], (245, 245, 245))
        cv2.polylines(frame, [tri_pts], True, (30, 30, 235), 6)
        cv2.rectangle(frame, (72, 385), (88, 412), (22, 22, 22), -1)
        # Corner number clutter '20' outside right border
        cv2.putText(frame, "20", (545, 365), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (22, 22, 22), 3)
        # Genuine black center dashes along the middle of the pink track
        for dy in (425, 365, 305):
            cv2.rectangle(frame, (318, dy), (334, dy + 24), (20, 20, 20), -1)

        pipeline = ColorAgnosticVisionPipeline()
        vis = pipeline.process(frame, dt=settings.SIM_DT_SEC)
        assert vis.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
        assert vis.boundary_visible is True
        assert vis.boundary.left_border_x_norm is not None
        assert vis.boundary.right_border_x_norm is not None
        assert vis.near_dashed_valid is True
        assert len(vis.tracking.dashed_points) >= 2
        # Every tracked dash must lie strictly along the center line (x~326), NEVER on the camel sign (x~80)
        for px, _ in vis.tracking.dashed_points:
            assert 285 <= px <= 370
        assert abs(vis.slope.lateral_error) < 0.15

    def test_curved_hairpin_solid_border_tracked_smoothly_without_dropping_out(self) -> None:
        """Verify RoadBoundaryObserver tracks curved 90-degree hairpin arc borders smoothly without linear rejection.

        input: none
        output: None
        """
        frame = np.full((480, 640, 3), (226, 226, 226), dtype=np.uint8)
        frame[:240, :] = (115, 112, 110)
        # Smooth sweeping 90-degree right-turn curved solid borders (outer left arc + inner right arc)
        left_arc = np.array(
            [
                [35, 478],
                [85, 425],
                [160, 375],
                [265, 332],
                [395, 300],
                [540, 285],
            ],
            dtype=np.int32,
        )
        right_arc = np.array(
            [
                [530, 478],
                [495, 435],
                [485, 395],
                [525, 365],
                [605, 352],
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [left_arc], False, (20, 20, 20), 12)
        cv2.polylines(frame, [right_arc], False, (20, 20, 20), 12)

        pipeline = ColorAgnosticVisionPipeline()
        vis = pipeline.process(frame, dt=settings.SIM_DT_SEC)
        assert vis.boundary_visible is True
        assert len(vis.boundary.guardrail_polylines) >= 1
        assert vis.boundary.left_border_x_norm is not None
        assert vis.boundary.right_border_x_norm is not None

    def test_real_vs_sim_horizon_separation_preserves_simulator_lookahead(self, tmp_path: object) -> None:
        """Verify calibrating real_roi_top_ratio never overwrites or blinds sim_roi_top_ratio.

        input: tmp_path (object) pytest temporary directory fixture
        output: None
        """

        profile = TunableProfile(sim_roi_top_ratio=0.52, real_roi_top_ratio=0.62, real_car_roi_top_ratio=0.62)
        saved_path = Path(str(tmp_path)) / "profile.json"
        ProfileManager.save(profile, saved_path)
        reloaded = ProfileManager.load(saved_path)
        assert reloaded.sim_roi_top_ratio == pytest.approx(0.52)
        assert reloaded.real_roi_top_ratio == pytest.approx(0.62)

        frame = np.full((480, 640, 3), (225, 225, 225), dtype=np.uint8)
        pipeline = ColorAgnosticVisionPipeline(profile=reloaded)
        sim_ratio = pipeline.configure_source_roi(is_live_rc=False)
        vis_sim = pipeline.process(frame)
        real_ratio = pipeline.configure_source_roi(is_live_rc=True)
        vis_real = pipeline.process(frame)
        assert sim_ratio == pytest.approx(0.52)
        assert real_ratio == pytest.approx(0.62)
        assert vis_sim.roi_y_start == int(round(480 * 0.52))
        assert vis_real.roi_y_start == int(round(480 * 0.62))
        assert vis_sim.roi_y_start < vis_real.roi_y_start

    def test_pinkr_empirical_surface_glare_and_off_road_warning_sign_occlusion(self) -> None:
        """Verify PinkR.jpeg empirical HSV pink foam mat isolates cleanly while occluding gray tiles and camel sign.

        input: none
        output: None
        """
        # Empirical PinkR.jpeg colors: pink foam BGR=(144, 118, 212) [H~172, S~113, V~212],
        # gray classroom floor tiles BGR=(148, 155, 160) outside the mat
        frame = np.full((480, 640, 3), (148, 155, 160), dtype=np.uint8)
        mat_poly = np.array([[55, 479], [110, 235], [560, 235], [600, 479]], dtype=np.int32)
        cv2.fillPoly(frame, [mat_poly], (144, 118, 212))
        # Curved solid black borders (left curved arc + right border) with glossy white glare break
        left_arc = np.array([[140, 479], [168, 415], [202, 355], [248, 305], [320, 272]], dtype=np.int32)
        cv2.polylines(frame, [left_arc], False, (15, 8, 27), 12)
        cv2.line(frame, (515, 479), (445, 270), (15, 8, 27), 12)
        cv2.rectangle(frame, (186, 368), (200, 380), (221, 221, 235), -1)
        # Red/white/black triangular camel warning sign on the pink mat OUTSIDE the left solid border
        sign_tri = np.array([[72, 435], [132, 435], [102, 365]], dtype=np.int32)
        cv2.fillPoly(frame, [sign_tri], (242, 242, 245))
        cv2.polylines(frame, [sign_tri], True, (25, 25, 225), 5)
        cv2.rectangle(frame, (94, 392), (110, 422), (15, 8, 27), -1)
        # Genuine black center dashes inside the pink track
        for dy in (425, 365, 310):
            cv2.rectangle(frame, (318, dy), (334, dy + 24), (15, 8, 27), -1)

        pipeline = ColorAgnosticVisionPipeline()
        vis = pipeline.process(frame, dt=settings.SIM_DT_SEC)
        assert vis.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
        assert vis.boundary_visible is True
        assert vis.near_dashed_valid is True
        assert len(vis.tracking.dashed_points) >= 2
        # Zero false dash locks on the off-road camel warning sign (x~102) or gray floor tiles (x<55, x>600)
        for px, _ in vis.tracking.dashed_points:
            assert 270 <= px <= 390
        assert abs(vis.slope.lateral_error) < 0.18

    def test_bottom_purple_led_glare_suppressed_without_corrupting_surface_or_dashes(self) -> None:
        """Verify bottom-strip purple RC LED illumination neither breaks mat isolation nor creates false dashes.

        input: none
        output: None
        """
        for mat_bgr in ((224, 224, 224), (144, 118, 212)):
            frame = np.full((480, 640, 3), mat_bgr, dtype=np.uint8)
            frame[:230, :] = (115, 115, 115)
            cv2.line(frame, (110, 479), (195, 255), (20, 20, 20), 10)
            cv2.line(frame, (530, 479), (445, 255), (20, 20, 20), 10)
            for dy in (410, 350, 295):
                cv2.rectangle(frame, (313, dy), (327, dy + 22), (20, 20, 20), -1)
            # Intense narrow purple/violet LED reflection (BGR=(210, 45, 165) -> OpenCV H~138, S~200, V~210)
            # across bottom ~10% of the frame (rows 450..479)
            frame[452:479, 170:470] = (210, 45, 165)

            pipeline = ColorAgnosticVisionPipeline()
            vis = pipeline.process(frame, dt=settings.SIM_DT_SEC)
            assert vis.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
            assert vis.near_dashed_valid is True
            assert len(vis.tracking.dashed_points) >= 2
            # No false dash centroid may be triggered inside the purple LED glare strip (y >= 452)
            for px, py in vis.tracking.dashed_points:
                assert py < 452
                assert abs(px - 320) < 40

    def test_no_fake_dual_border_midpoint_in_empty_side_gap_and_3d_hud_nav_banner(self) -> None:
        """Verify two side-by-side borders without center dashes never hallucinate a road and 3D HUD renders cleanly.

        input: none
        output: None
        """
        # Pink mat with TWO parallel solid borders both on the LEFT side (empty between-lane gap like 174929 f=195)
        # and ZERO center dashes between them
        frame = np.full((480, 640, 3), (144, 118, 212), dtype=np.uint8)
        frame[:240, :] = (148, 155, 160)
        cv2.line(frame, (30, 479), (120, 260), (15, 8, 27), 12)
        cv2.line(frame, (190, 479), (245, 260), (15, 8, 27), 12)

        pipeline = ColorAgnosticVisionPipeline()
        vis = pipeline.process(frame, dt=settings.SIM_DT_SEC)
        assert vis.tracking.reconstructed_from_borders is False
        assert len(vis.tracking.dashed_points) == 0

        # Render 3D dash spheres + top-center navigation arrow across all 3 intent states without error
        renderer = TeslaOverlayRenderer()
        for intent, locked in (
            (settings.NAV_INTENT_STRAIGHT, False),
            (settings.NAV_INTENT_TURN_RIGHT, True),
            (settings.NAV_INTENT_TURN_LEFT, True),
        ):
            out = renderer.render(
                frame_bgr=frame,
                vision=vis,
                wheel_pct=50.0,
                speed_pct=25.0,
                nav_intent=intent,
                nav_committed=locked,
                nav_confidence=0.92,
            )
            assert out.shape == frame.shape
            # Top-center banner region must be modified by the directional arrow HUD
            assert not np.array_equal(out[10:70, 220:420], frame[10:70, 220:420])

    def test_outer_border_top_floor_and_wall_endpoint_fragments_rejected(self) -> None:
        """Verify glare-split outer-border fragments touching floor or wall tangent endpoints never become dashes.

        input: none
        output: None
        """
        # Pink foam mat with gray hallway floor directly above the outer left border (mimics 183409 0:00:46)
        frame = np.full((480, 640, 3), (148, 155, 160), dtype=np.uint8)
        mat_poly = np.array([[0, 479], [0, 365], [639, 325], [639, 479]], dtype=np.int32)
        cv2.fillPoly(frame, [mat_poly], (144, 118, 212))
        # Sweeping diagonal left outer solid border broken by glare near x=310..345
        cv2.line(frame, (15, 475), (305, 362), (15, 8, 27), 10)
        # Glare-isolated fragment sitting collinearly off the border tip right at the mat-to-floor seam
        cv2.line(frame, (345, 349), (382, 342), (15, 8, 27), 8)
        # Isolated stray edge smudge near bottom-left corner (mimics 183409 0:00:47 '4מ' artifact)
        cv2.rectangle(frame, (18, 435), (42, 455), (15, 8, 27), -1)

        pipeline = ColorAgnosticVisionPipeline()
        vis = pipeline.process(frame, dt=settings.SIM_DT_SEC)
        assert vis.boundary_visible is True
        # Neither the mat-edge glare fragment (x~363) nor the extreme left edge artifact (x~30) may be tracked!
        assert len(vis.tracking.dashed_points) == 0
        assert vis.near_dashed_valid is False

    def test_colored_mat_perceptual_brightness_polarity_and_off_mat_surface_fingerprint(self) -> None:
        """Verify shaded pink mat keeps DARK_ON_LIGHT polarity under glare and rejects gray off-mat floor smudges.

        input: none
        output: None
        """
        # Shaded pink mat (HSV ~ (168, 144, 175), grayscale luma ~ 112 < 116) with bright ceiling glare & black dashes
        pink_frame = np.full((360, 640, 3), (120, 72, 175), dtype=np.uint8)
        # Overhead bright white ceiling-light reflection patch inside the pink mat
        cv2.ellipse(pink_frame, (500, 290), (55, 22), 0, 0, 360, (238, 232, 245), -1)
        # Clean vertical center dashed line
        for y0, y1 in ((345, 312), (288, 260), (242, 222)):
            cv2.line(pink_frame, (320, y0), (320, y1), (18, 14, 24), 10)

        pipeline = ColorAgnosticVisionPipeline()
        pipeline.configure_source_roi(is_live_rc=True)

        # Feed >= TRACK_SURFACE_LOCK_MIN_FRAMES frames to lock the track surface fingerprint
        vis = None
        for _ in range(settings.TRACK_SURFACE_LOCK_MIN_FRAMES + 2):
            vis = pipeline.process(pink_frame, dt=settings.SIM_DT_SEC)
            assert vis.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
            assert vis.near_dashed_valid is True
            assert len(vis.tracking.dashed_points) >= 2
            assert vis.road_surface_ratio > 0.50

        # Now feed a bare gray classroom floor frame with a dark dirt smudge (mimics f=2391 off-mat)
        floor_frame = np.full((360, 640, 3), (78, 86, 89), dtype=np.uint8)
        cv2.circle(floor_frame, (310, 305), 14, (28, 30, 32), -1)
        off_vis = pipeline.process(floor_frame, dt=settings.SIM_DT_SEC)
        assert off_vis.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
        assert off_vis.road_surface_ratio < settings.ROAD_SURFACE_MIN_RECOVERY_RATIO
        assert off_vis.near_dashed_valid is False
        assert len(off_vis.tracking.dashed_points) == 0

        # After reset(), switching to a dark asphalt track with white lines resolves LIGHT_ON_DARK cleanly
        pipeline.reset()
        dark_frame = np.full((360, 640, 3), (42, 42, 42), dtype=np.uint8)
        for y0, y1 in ((345, 312), (288, 260), (242, 222)):
            cv2.line(dark_frame, (320, y0), (320, y1), (240, 240, 240), 10)
        dark_vis = pipeline.process(dark_frame, dt=settings.SIM_DT_SEC)
        assert dark_vis.detected_polarity == settings.POLARITY_LIGHT_ON_DARK

    def test_curved_corner_dashes_40_to_55_deg_chain_into_multi_dash_lock(self) -> None:
        """Verify curved corner dashes angled ~45 deg chain bottom-up into >= 2 verified dashes.

        input: none
        output: None
        """
        frame = np.full((360, 640, 3), (138, 108, 200), dtype=np.uint8)
        # Three center dashes curving left at ~45 deg from bottom-center upward (mimics f=1260 / f=5020)
        cv2.line(frame, (345, 345), (312, 312), (16, 12, 22), 11)
        cv2.line(frame, (282, 282), (255, 256), (16, 12, 22), 9)
        cv2.line(frame, (226, 234), (204, 218), (16, 12, 22), 7)

        pipeline = ColorAgnosticVisionPipeline()
        pipeline.configure_source_roi(is_live_rc=True)
        vis = pipeline.process(frame, dt=settings.SIM_DT_SEC)
        assert vis.near_dashed_valid is True
        assert len(vis.tracking.dashed_points) >= 2
        assert vis.near_slope < -0.25
        assert vis.far_slope < -0.45

    def test_close_up_wide_black_dash_global_fill_and_sweeping_wall_slope_protection(self) -> None:
        """Verify wide close-up black dashes stay solid via global fill and sweeping '/' walls stay LEFT.

        input: none
        output: None
        """
        # 1. Wide close-up black dashes (56px wide > local box filter!) on pink foam mat
        pink = settings.SIM_THEME_PINK_MAT_BGR
        frame = np.full((480, 640, 3), pink, dtype=np.uint8)
        frame[:240, :] = (128, 130, 134)
        cv2.line(frame, (55, 479), (155, 255), (18, 20, 22), 14)
        cv2.line(frame, (585, 479), (485, 255), (18, 20, 22), 14)
        # Giant close-up bottom dash (56x64 px) + mid/far dashes
        cv2.rectangle(frame, (292, 395), (348, 459), (18, 20, 22), -1)
        cv2.rectangle(frame, (304, 330), (336, 366), (18, 20, 22), -1)
        cv2.rectangle(frame, (311, 280), (329, 304), (18, 20, 22), -1)

        pipeline = ColorAgnosticVisionPipeline()
        pipeline.configure_source_roi(is_live_rc=True)
        vis = pipeline.process(frame, dt=settings.SIM_DT_SEC)
        assert vis.near_dashed_valid is True
        assert len(vis.tracking.dashed_points) >= 2
        assert abs(vis.e_near) < 0.15

        # 2. Single sweeping '/' diagonal outer LEFT wall crossing center upward-right -> MUST stay LEFT!
        sweep = np.full((480, 640, 3), pink, dtype=np.uint8)
        sweep[:240, :] = (128, 130, 134)
        arc = np.array(
            [[210, 478], [285, 420], [385, 360], [505, 315], [635, 295]],
            dtype=np.int32,
        )
        cv2.polylines(sweep, [arc], isClosed=False, color=(18, 20, 22), thickness=24)
        pipeline.reset()
        vis_sweep = pipeline.process(sweep, dt=settings.SIM_DT_SEC)
        assert vis_sweep.boundary_visible is True
        assert vis_sweep.boundary_side == settings.BOUNDARY_SIDE_LEFT

    def test_hud_panel_scales_compactly_without_overlapping_nav_banner_on_360p(self) -> None:
        """Verify top-left HUD card stays compact on 640x360 without overlapping nav banner or horizon.

        input: none
        output: None
        """
        frame = np.full((360, 640, 3), (120, 120, 120), dtype=np.uint8)
        frame[210:, :] = settings.SIM_THEME_PINK_MAT_BGR
        pipeline = ColorAgnosticVisionPipeline()
        pipeline.configure_source_roi(is_live_rc=True)
        vis = pipeline.process(frame, dt=settings.SIM_DT_SEC)
        renderer = TeslaOverlayRenderer()
        out = renderer.render(
            frame,
            vis,
            wheel_pct=50.0,
            speed_pct=45.0,
            fps=28.0,
            mode=settings.MODE_AUTONOMOUS,
            show_horizon=True,
            show_debug_mask=True,
            control_tier=settings.CONTROL_TIER_BOUNDARY_TURN,
            upcoming_turn_label="RIGHT",
            nav_intent=settings.NAV_INTENT_TURN_RIGHT,
            nav_committed=True,
            nav_confidence=0.95,
        )
        # Clear vertical corridor between top-left HUD (~x<=245) and centered nav banner (~x>=260)
        assert np.array_equal(out[5:115, 246:256], frame[5:115, 246:256])
        # Clear horizontal band between bottom of HUD (~y<=110) and ROI horizon label
        clear_bottom = max(120, vis.roi_y_start - 20)
        assert clear_bottom > 115
        assert np.array_equal(out[115:clear_bottom, 5:230], frame[115:clear_bottom, 5:230])

    def test_pipeline_and_renderer_handle_malformed_nan_and_invalid_inputs_gracefully(self) -> None:
        """Verify vision pipeline and HUD renderer sanitize NaN/float/OOB inputs and reject invalid shapes.

        input: none
        output: None
        """
        pipeline = ColorAgnosticVisionPipeline()
        renderer = TeslaOverlayRenderer()

        # 1D invalid shape and None must raise explicit ValueError
        with pytest.raises(ValueError):
            pipeline.process(np.zeros((64,), dtype=np.uint8))
        with pytest.raises(ValueError):
            pipeline.process(None)  # type: ignore[arg-type]

        # Float32 frame containing NaN and Inf must be sanitized without crashing
        noisy_float = np.full((240, 320, 3), 180.0, dtype=np.float32)
        noisy_float[10, 10, 0] = float("nan")
        noisy_float[20, 20, 1] = float("inf")
        vis_float = pipeline.process(noisy_float, dt=float("nan"))
        assert vis_float is not None

        # Grayscale 2D and 4-channel BGRA frames must also process cleanly
        vis_gray = pipeline.process(np.full((240, 320), 200, dtype=np.uint8))
        assert vis_gray is not None
        vis_bgra = pipeline.process(np.full((240, 320, 4), 200, dtype=np.uint8))
        assert vis_bgra is not None

        # Renderer must reject None/empty frames explicitly
        with pytest.raises(ValueError):
            renderer.render(None, vis_float)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            renderer.render(np.array([], dtype=np.uint8), vis_float)

        # Renderer must sanitize NaN, Inf, OOB wheel, and negative speed cleanly
        base_frame = np.full((240, 320, 3), 150, dtype=np.uint8)
        rendered = renderer.render(
            base_frame,
            vis_float,
            wheel_pct=float("nan"),
            speed_pct=-42.0,
            fps=float("inf"),
            frame_age_ms=float("nan"),
            nav_confidence=float("nan"),
        )
        assert rendered.shape == base_frame.shape
        assert rendered.dtype == np.uint8

        rendered_oob = renderer.render(
            base_frame,
            vis_float,
            wheel_pct=999.0,
            speed_pct=250.0,
            fps=-10.0,
        )
        assert rendered_oob.shape == base_frame.shape

