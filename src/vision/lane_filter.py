"""Temporal dt-aware lane filter with outlier gating and continuous confidence decay.

Provides alpha-beta smoothing over multi-zone lane geometry, rejects abrupt
single-frame measurement jumps until confirmed over consecutive frames, and
decays tracking confidence smoothly over elapsed time during missed detections.
"""

import math
from typing import Optional, Tuple

from src.config import settings
from src.vision.models import LaneTrackingResult, SlopeAnalysis


class TemporalLaneFilter:
    """Filters multi-zone lane estimates across variable frame rates with outlier gating.

    input: none
    output: instantiated TemporalLaneFilter with clean initial state
    """

    def __init__(self) -> None:
        """Initialize internal filtered lane state and outlier persistence counters.

        input: none
        output: None
        """
        self._initialized: bool = False
        self._e_near: float = 0.0
        self._e_near_vel: float = 0.0
        self._e_far: float = 0.0
        self._e_mid: float = 0.0
        self._lateral_error: float = 0.0
        self._near_slope: float = 0.0
        self._far_slope: float = 0.0
        self._bend_metric: float = 0.0
        self._confidence: float = 0.0
        self._missed_time_sec: float = 0.0
        self._outlier_streak: int = 0

    def get_predicted_prior(self, dt: float = settings.SIM_DT_SEC) -> Optional[float]:
        """Return predicted near-field normalized lateral position for spatial candidate scoring.

        input: dt (float) expected step interval in seconds
        output: predicted normalized lateral offset in [-1.0, 1.0], or None if uninitialized/stale
        """
        if not self._initialized or self._missed_time_sec > settings.BLIND_VELOCITY_HOLD_MAX_SEC:
            return None
        safe_dt = max(
            settings.PID_MIN_DT_SEC,
            min(settings.PID_MAX_DT_SEC, float(dt) if math.isfinite(dt) else settings.SIM_DT_SEC),
        )
        return self._clamp(self._e_near + self._e_near_vel * safe_dt, -1.0, 1.0)

    def reset(self) -> None:
        """Reset all temporal filter estimates, confidence, and outlier counters.

        input: none
        output: None
        """
        self._initialized = False
        self._e_near = 0.0
        self._e_near_vel = 0.0
        self._e_far = 0.0
        self._e_mid = 0.0
        self._lateral_error = 0.0
        self._near_slope = 0.0
        self._far_slope = 0.0
        self._bend_metric = 0.0
        self._confidence = 0.0
        self._missed_time_sec = 0.0
        self._outlier_streak = 0

    def update(
        self,
        tracking: LaneTrackingResult,
        slope: SlopeAnalysis,
        dt: float,
    ) -> Tuple[LaneTrackingResult, SlopeAnalysis]:
        """Update temporal lane estimate with outlier rejection and dt-aware confidence decay.

        input: tracking (LaneTrackingResult), slope (SlopeAnalysis), dt (float)
        output: tuple of filtered (LaneTrackingResult, SlopeAnalysis)
        """
        safe_dt = max(
            settings.PID_MIN_DT_SEC,
            min(settings.PID_MAX_DT_SEC, float(dt) if math.isfinite(dt) else settings.SIM_DT_SEC),
        )

        # Case 1: No live dash detection this frame -> decay confidence & bounded hold
        if not tracking.detected:
            self._missed_time_sec += safe_dt
            self._outlier_streak = 0
            if not self._initialized:
                return (tracking, self._copy_slope(slope, missed_time_sec=self._missed_time_sec))

            # Extrapolate lateral velocity only during brief hold window; stop afterward
            if self._missed_time_sec <= settings.BLIND_VELOCITY_HOLD_MAX_SEC:
                self._e_near = self._clamp(self._e_near + self._e_near_vel * safe_dt, -1.0, 1.0)
                self._lateral_error = self._clamp(
                    self._lateral_error + self._e_near_vel * safe_dt, -1.0, 1.0
                )
            else:
                self._e_near_vel = 0.0

            decay = math.exp(-safe_dt / max(settings.EPSILON_SAFE_DIV, settings.CONFIDENCE_DECAY_TAU_SEC))
            self._confidence = self._clamp(self._confidence * decay, 0.0, 1.0)
            filtered_tracking = LaneTrackingResult(
                detected=tracking.detected,
                using_turn_memory=tracking.using_turn_memory,
                confidence=self._confidence,
                center_points=tracking.center_points,
                left_boundary=tracking.left_boundary,
                right_boundary=tracking.right_boundary,
                dashed_points=tracking.dashed_points,
                observations=tracking.observations,
                near_border_proximity=tracking.near_border_proximity,
                last_known_lane_side=tracking.last_known_lane_side,
                rejected_border_contours=tracking.rejected_border_contours,
                near_dashed_valid=tracking.near_dashed_valid,
                reconstructed_from_borders=tracking.reconstructed_from_borders,
            )
            filtered_slope = self._copy_slope(
                slope,
                near_slope=self._near_slope,
                far_slope=self._far_slope,
                lateral_error=self._lateral_error,
                near_lateral_error=self._e_near,
                mid_lateral_error=self._e_mid,
                far_lateral_error=self._e_far,
                bend_metric=self._bend_metric,
                curvature_delta=self._far_slope - self._near_slope,
                missed_time_sec=self._missed_time_sec,
                outlier_rejected=False,
            )
            return (filtered_tracking, filtered_slope)

        # Case 2: Live detection present -> evaluate multi-zone confidence & outlier gate
        zone_conf = self._compute_zone_confidence(tracking, slope)
        if not self._initialized:
            self._initialized = True
            self._e_near = slope.near_lateral_error
            self._e_near_vel = 0.0
            self._e_far = slope.far_lateral_error
            self._e_mid = slope.mid_lateral_error
            self._lateral_error = slope.lateral_error
            self._near_slope = slope.near_slope
            self._far_slope = slope.far_slope
            self._bend_metric = slope.bend_metric
            self._confidence = zone_conf
            self._missed_time_sec = 0.0
            self._outlier_streak = 0
            return (
                self._with_confidence(tracking, self._confidence),
                self._copy_slope(slope, missed_time_sec=0.0, outlier_rejected=False),
            )

        # Predict current lateral position via short-horizon alpha-beta state
        pred_e_near = self._clamp(self._e_near + self._e_near_vel * safe_dt, -1.0, 1.0)
        lat_jump = abs(slope.lateral_error - self._lateral_error)
        near_jump = abs(slope.near_lateral_error - pred_e_near)
        slope_jump = abs(slope.near_slope - self._near_slope)
        is_outlier = (
            self._missed_time_sec <= settings.BLIND_VELOCITY_HOLD_MAX_SEC
            and (
                lat_jump > settings.OUTLIER_LATERAL_JUMP_GATE
                or near_jump > settings.OUTLIER_LATERAL_JUMP_GATE
                or slope_jump > settings.OUTLIER_SLOPE_JUMP_GATE_RAD
            )
        )

        if is_outlier:
            self._outlier_streak += 1
            # Damp lateral velocity on every rejected outlier frame to prevent runaway extrapolation
            self._e_near_vel *= settings.FILTER_REJECT_VELOCITY_DECAY
            if self._outlier_streak < settings.OUTLIER_RELOCK_CONSECUTIVE_FRAMES:
                # Reject abrupt single-frame outlier; hold predicted state with mild conf decay
                decay = math.exp(
                    -safe_dt / max(settings.EPSILON_SAFE_DIV, settings.CONFIDENCE_DECAY_TAU_SEC)
                )
                self._confidence = self._clamp(self._confidence * decay, 0.0, 1.0)
                return (
                    self._with_confidence(tracking, self._confidence),
                    self._copy_slope(
                        slope,
                        near_slope=self._near_slope,
                        far_slope=self._far_slope,
                        lateral_error=self._lateral_error,
                        near_lateral_error=self._e_near,
                        mid_lateral_error=self._e_mid,
                        far_lateral_error=self._e_far,
                        bend_metric=self._bend_metric,
                        curvature_delta=self._far_slope - self._near_slope,
                        missed_time_sec=self._missed_time_sec,
                        outlier_rejected=True,
                    ),
                )
            # Persistent for N consecutive frames -> snap cleanly to confirmed new lock
            self._e_near = slope.near_lateral_error
            self._e_near_vel = 0.0
            self._e_far = slope.far_lateral_error
            self._e_mid = slope.mid_lateral_error
            self._lateral_error = slope.lateral_error
            self._near_slope = slope.near_slope
            self._far_slope = slope.far_slope
            self._bend_metric = slope.bend_metric
            self._confidence = zone_conf
            self._missed_time_sec = 0.0
            self._outlier_streak = 0
            return (
                self._with_confidence(tracking, self._confidence),
                self._copy_slope(slope, missed_time_sec=0.0, outlier_rejected=False),
            )
        else:
            self._outlier_streak = 0

        # dt-aware exponential smoothing (invariant across variable frame rates)
        alpha_lat = 1.0 - math.exp(
            -safe_dt / max(settings.EPSILON_SAFE_DIV, settings.LANE_FILTER_LATERAL_TAU_SEC)
        )
        alpha_slp = 1.0 - math.exp(
            -safe_dt / max(settings.EPSILON_SAFE_DIV, settings.LANE_FILTER_SLOPE_TAU_SEC)
        )

        prev_e_near = self._e_near
        self._e_near = pred_e_near + alpha_lat * (slope.near_lateral_error - pred_e_near)
        inst_vel = (self._e_near - prev_e_near) / safe_dt
        self._e_near_vel = self._clamp(
            (1.0 - settings.LANE_FILTER_VELOCITY_ALPHA) * self._e_near_vel
            + settings.LANE_FILTER_VELOCITY_ALPHA * inst_vel,
            -settings.LANE_FILTER_MAX_VELOCITY,
            settings.LANE_FILTER_MAX_VELOCITY,
        )

        self._e_far = self._e_far + alpha_lat * (slope.far_lateral_error - self._e_far)
        self._e_mid = self._e_mid + alpha_lat * (slope.mid_lateral_error - self._e_mid)
        self._lateral_error = self._lateral_error + alpha_lat * (
            slope.lateral_error - self._lateral_error
        )
        self._near_slope = self._near_slope + alpha_slp * (slope.near_slope - self._near_slope)
        self._far_slope = self._far_slope + alpha_slp * (slope.far_slope - self._far_slope)
        self._bend_metric = self._bend_metric + alpha_lat * (
            slope.bend_metric - self._bend_metric
        )
        self._confidence = self._confidence + alpha_lat * (zone_conf - self._confidence)
        self._missed_time_sec = 0.0

        filtered_delta = self._far_slope - self._near_slope
        filtered_curv = self._clamp(
            (
                settings.CURVATURE_SLOPE_WEIGHT * self._far_slope
                + settings.CURVATURE_DELTA_WEIGHT * filtered_delta
            )
            / max(settings.EPSILON_SAFE_DIV, settings.GROUND_HEADING_CURVATURE_NORMALIZER),
            -1.0,
            1.0,
        )

        return (
            self._with_confidence(tracking, self._confidence),
            self._copy_slope(
                slope,
                near_slope=self._near_slope,
                far_slope=self._far_slope,
                curvature=filtered_curv,
                lateral_error=self._lateral_error,
                near_lateral_error=self._e_near,
                mid_lateral_error=self._e_mid,
                far_lateral_error=self._e_far,
                bend_metric=self._bend_metric,
                curvature_delta=filtered_delta,
                missed_time_sec=0.0,
                outlier_rejected=False,
            ),
        )

    @staticmethod
    def _compute_zone_confidence(
        tracking: LaneTrackingResult,
        slope: SlopeAnalysis,
    ) -> float:
        """Score continuous tracking confidence from multi-zone coverage and blob quality.

        input: tracking (LaneTrackingResult), slope (SlopeAnalysis)
        output: confidence float strictly in [0.0, 1.0]
        """
        both_zones = slope.near_zone_detected and slope.far_zone_detected
        zone_base = (
            settings.CONFIDENCE_BOTH_ZONES_BASE
            if both_zones
            else settings.CONFIDENCE_SINGLE_ZONE_BASE
        )
        blended = (
            settings.CONFIDENCE_COVERAGE_WEIGHT * zone_base
            + settings.CONFIDENCE_STRIP_WEIGHT * tracking.confidence
        )
        return max(0.0, min(1.0, float(blended)))

    @staticmethod
    def _with_confidence(
        tracking: LaneTrackingResult,
        confidence: float,
    ) -> LaneTrackingResult:
        """Clone a LaneTrackingResult with updated filtered tracking confidence.

        input: tracking (LaneTrackingResult), confidence (float)
        output: LaneTrackingResult carrying the updated confidence score
        """
        return LaneTrackingResult(
            detected=tracking.detected,
            using_turn_memory=tracking.using_turn_memory,
            confidence=max(0.0, min(1.0, float(confidence))),
            center_points=tracking.center_points,
            left_boundary=tracking.left_boundary,
            right_boundary=tracking.right_boundary,
            dashed_points=tracking.dashed_points,
            observations=tracking.observations,
            near_border_proximity=tracking.near_border_proximity,
            last_known_lane_side=tracking.last_known_lane_side,
            rejected_border_contours=tracking.rejected_border_contours,
            near_dashed_valid=tracking.near_dashed_valid,
            reconstructed_from_borders=tracking.reconstructed_from_borders,
            near_dashed_points=tracking.near_dashed_points,
            far_preview_points=tracking.far_preview_points,
        )

    @staticmethod
    def _copy_slope(
        slope: SlopeAnalysis,
        **overrides: object,
    ) -> SlopeAnalysis:
        """Clone a SlopeAnalysis applying selected filtered scalar field overrides.

        input: slope (SlopeAnalysis), overrides (keyword field replacements)
        output: new SlopeAnalysis instance with overrides applied
        """
        return SlopeAnalysis(
            segments=slope.segments,
            near_slope=float(overrides.get("near_slope", slope.near_slope)),
            far_slope=float(overrides.get("far_slope", slope.far_slope)),
            curvature=float(overrides.get("curvature", slope.curvature)),
            lateral_error=float(overrides.get("lateral_error", slope.lateral_error)),
            target_point=slope.target_point,
            near_lateral_error=float(
                overrides.get("near_lateral_error", slope.near_lateral_error)
            ),
            mid_lateral_error=float(
                overrides.get("mid_lateral_error", slope.mid_lateral_error)
            ),
            far_lateral_error=float(
                overrides.get("far_lateral_error", slope.far_lateral_error)
            ),
            bend_metric=float(overrides.get("bend_metric", slope.bend_metric)),
            curvature_delta=float(overrides.get("curvature_delta", slope.curvature_delta)),
            dash_segments=slope.dash_segments,
            ground_points=slope.ground_points,
            cross_track_error_m=slope.cross_track_error_m,
            near_zone_detected=slope.near_zone_detected,
            far_zone_detected=slope.far_zone_detected,
            near_target_point=slope.near_target_point,
            far_target_point=slope.far_target_point,
            near_zone_y=slope.near_zone_y,
            far_zone_y=slope.far_zone_y,
            missed_time_sec=float(overrides.get("missed_time_sec", slope.missed_time_sec)),
            outlier_rejected=bool(overrides.get("outlier_rejected", slope.outlier_rejected)),
        )

    @staticmethod
    def _clamp(value: float, lower: float, upper: float) -> float:
        """Clamp a float value between inclusive lower and upper bounds.

        input: value (float), lower (float), upper (float)
        output: clamped float value
        """
        return max(lower, min(upper, float(value)))
