"""Unit tests for segment-by-segment slope and curvature analysis.

Description:
    Validates exact ``dx/dy`` slope computation, heading angle signs, near vs.
    far curvature estimation, lookahead lateral error normalization, and safe
    handling of empty/insufficient point sets.
"""

import pytest

from src.vision import LaneTrackingResult, SlopeAnalyzer


class TestSlopeAnalyzer:
    """Verifies segment-by-segment slope, heading angle, and curvature math.

    Description:
        Tests straight, left-curving, right-curving, laterally shifted, and
        empty lane center trajectories.
    """

    def test_straight_centered_trajectory_yields_zero_slope_and_error(self) -> None:
        """Verify vertical centerline at frame midpoint produces zero slope and error.

        Description:
            Feeds a perfectly centered vertical polyline bottom-to-top and
            asserts all segment slopes, curvature, and lateral_error equal 0.

        Args:
            None.

        Returns:
            None.
        """
        tracking = LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=1.0,
            center_points=[(320, 460), (320, 400), (320, 340), (320, 280)],
        )
        analysis = SlopeAnalyzer.analyze(
            tracking=tracking,
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
        )
        assert len(analysis.segments) == 3
        assert all(seg.slope_dx_dy == pytest.approx(0.0) for seg in analysis.segments)
        assert all(seg.angle_deg == pytest.approx(0.0) for seg in analysis.segments)
        assert analysis.near_slope == pytest.approx(0.0)
        assert analysis.far_slope == pytest.approx(0.0)
        assert analysis.curvature == pytest.approx(0.0)
        assert analysis.lateral_error == pytest.approx(0.0)

    def test_right_curving_trajectory_yields_positive_slopes_and_curvature(self) -> None:
        """Verify lane bending right toward the horizon gives positive slope & curvature.

        Description:
            Constructs an accelerating rightward curve and asserts positive
            segment slopes, ``far_slope > near_slope``, positive curvature, and
            positive lateral error.

        Args:
            None.

        Returns:
            None.
        """
        tracking = LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=0.95,
            center_points=[(320, 460), (340, 410), (380, 360), (440, 310)],
        )
        analysis = SlopeAnalyzer.analyze(
            tracking=tracking,
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
        )
        assert len(analysis.segments) == 3
        assert analysis.segments[0].slope_dx_dy == pytest.approx(20.0 / 50.0)
        assert analysis.segments[2].slope_dx_dy == pytest.approx(60.0 / 50.0)
        assert analysis.far_slope > analysis.near_slope > 0.0
        assert analysis.curvature > 0.0
        assert analysis.lateral_error > 0.0

    def test_left_curving_trajectory_yields_negative_slopes_and_curvature(self) -> None:
        """Verify lane bending left toward the horizon gives negative slope & curvature.

        Description:
            Mirrors the curve leftward and asserts negative slopes, negative
            curvature, and negative lateral error bounded within [-1.0, 1.0].

        Args:
            None.

        Returns:
            None.
        """
        tracking = LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=0.95,
            center_points=[(320, 460), (295, 410), (250, 360), (190, 310)],
        )
        analysis = SlopeAnalyzer.analyze(
            tracking=tracking,
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
        )
        assert analysis.near_slope < 0.0
        assert analysis.far_slope < analysis.near_slope
        assert -1.0 <= analysis.curvature < 0.0
        assert -1.0 <= analysis.lateral_error < 0.0

    def test_empty_trajectory_returns_neutral_defaults(self) -> None:
        """Verify empty tracking output safely yields neutral zero metrics.

        Description:
            Ensures no division-by-zero or index error occurs when fewer than
            ``MIN_POINTS_FOR_SLOPE`` points are available.

        Args:
            None.

        Returns:
            None.
        """
        tracking = LaneTrackingResult(
            detected=False,
            using_turn_memory=False,
            confidence=0.0,
            center_points=[],
        )
        analysis = SlopeAnalyzer.analyze(
            tracking=tracking,
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
        )
        assert analysis.segments == []
        assert analysis.curvature == 0.0
        assert analysis.lateral_error == 0.0
        assert analysis.curvature_delta == 0.0
        assert analysis.target_point == (320, 372)

    def test_dashed_line_near_far_slope_and_curvature_delta_on_entry_and_apex(self) -> None:
        """Verify consecutive dashed-line segments compute exact entry & apex slopes.

        Description:
            Tests three physical scenarios directly from bottom-to-top
            ``dashed_points``:
              1. Corner entry (tightening right curve) -> ``far_slope > near_slope > 0``
                 and ``curvature_delta > 0``.
              2. Apex exit (straightening right curve) -> ``|far_slope| < |near_slope|``
                 and ``curvature_delta < 0``.
              3. Straight lane shifted right (pinhole perspective convergence) ->
                 ground-plane projection removes vanishing-point slope bias while
                 preserving positive ``cross_track_error_m``.

        Args:
            None.

        Returns:
            None.
        """
        # 1. Corner entry: dashes curve sharply right in upper ROI
        entry_dashes = [(320, 455), (328, 420), (344, 385), (382, 350), (442, 315)]
        entry_tracking = LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=0.95,
            center_points=entry_dashes,
            dashed_points=entry_dashes,
        )
        entry = SlopeAnalyzer.analyze(
            tracking=entry_tracking,
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
        )
        assert len(entry.dash_segments) == len(entry_dashes) - 1
        assert entry.far_slope > entry.near_slope > 0.0
        assert entry.curvature_delta == pytest.approx(entry.far_slope - entry.near_slope)
        assert entry.curvature_delta > 0.0
        assert len(entry.ground_points) == len(entry_dashes)

        # 2. Apex exit: near dashes still angle right while upper dashes straighten out
        apex_dashes = [(240, 455), (310, 420), (355, 385), (355, 350), (345, 315)]
        apex_tracking = LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=0.95,
            center_points=apex_dashes,
            dashed_points=apex_dashes,
        )
        apex = SlopeAnalyzer.analyze(
            tracking=apex_tracking,
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
        )
        assert apex.near_slope > 0.0
        assert abs(apex.far_slope) < abs(apex.near_slope)
        assert apex.curvature_delta < 0.0

        # 3. Straight dashed line at constant +0.25m right offset (converging to vanishing point)
        #    u(v) = 320 + (0.25 / 0.48) * (v - 230.4) -> constant ground Y = +0.25m
        vh = 480.0 * 0.48
        straight_offset_dashes = [
            (int(round(320.0 + (0.25 / 0.48) * (y - vh))), y)
            for y in (455, 420, 385, 350, 315)
        ]
        straight_tracking = LaneTrackingResult(
            detected=True,
            using_turn_memory=False,
            confidence=0.95,
            center_points=straight_offset_dashes,
            dashed_points=straight_offset_dashes,
        )
        straight_off = SlopeAnalyzer.analyze(
            tracking=straight_tracking,
            frame_width=640,
            frame_height=480,
            roi_y_start=264,
        )
        assert abs(straight_off.near_slope) < 0.05
        assert abs(straight_off.far_slope) < 0.05
        assert abs(straight_off.curvature_delta) < 0.05
        assert straight_off.cross_track_error_m > 0.20
