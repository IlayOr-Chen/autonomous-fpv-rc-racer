"""Ground-plane perspective homography projector for bird's-eye dash geometry.

Maps camera pixel centroids ``(u, v)`` inside the lower ROI onto a flat 2D
ground coordinate frame ``(X_ground_m, Y_ground_m)`` relative to the car so
inter-dash spacing, segment slopes, curvature, and Pure Pursuit lookahead
distances are physically accurate without low-camera perspective distortion.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.config import settings
from src.config.settings import ChassisKinematicsProfile


class GroundPlaneProjector:
    """Maps camera pixel coordinates to flat bird's-eye 2D ground coordinates in meters.

    input: frame_width (int), frame_height (int), roi_y_start (int), camera_center_offset_pct (float)
    output: configured GroundPlaneProjector holding a cached 3x3 perspective homography
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        roi_y_start: int,
        camera_center_offset_pct: float = settings.DEFAULT_CAMERA_CENTER_OFFSET_PCT,
        chassis_profile: Optional[ChassisKinematicsProfile] = None,
    ) -> None:
        """Build a 3x3 perspective homography matrix calibrated to the active frame ROI and chassis profile.

        input: frame_width (int), frame_height (int), roi_y_start (int), camera_center_offset_pct (float), chassis_profile (Optional[ChassisKinematicsProfile])
        output: None
        """
        self._frame_width: int = max(1, int(frame_width))
        self._frame_height: int = max(2, int(frame_height))
        self._roi_y_start: int = max(0, min(self._frame_height - 1, int(roi_y_start)))
        self._camera_center_offset_pct: float = float(camera_center_offset_pct)
        self._chassis: ChassisKinematicsProfile = (
            chassis_profile if chassis_profile is not None else settings.SIM_CHASSIS_PROFILE
        )
        self._homography: np.ndarray = self._build_homography()

    @property
    def chassis_profile(self) -> ChassisKinematicsProfile:
        """Return active physical chassis profile governing camera height and lane scale.

        input: none
        output: ChassisKinematicsProfile dataclass
        """
        return self._chassis

    @property
    def homography_matrix(self) -> np.ndarray:
        """Return a copy of the active 3x3 camera-to-ground homography matrix.

        input: none
        output: 3x3 float64 NumPy homography matrix
        """
        return self._homography.copy()

    def _build_homography(self) -> np.ndarray:
        """Compute the physically calibrated 4-point perspective homography from ROI pixels to ground meters.

        input: none
        output: 3x3 float64 perspective transform matrix mapping (u, v) -> (X_lat_m, Z_fwd_m)
        """
        w = float(self._frame_width)
        half_w = max(1.0, w * 0.5)
        center_frac = 0.5 + (self._camera_center_offset_pct / settings.PERCENT_SCALE)
        cal_center_x = w * float(
            np.clip(
                center_frac,
                settings.CAMERA_CENTER_FRACTION_MIN,
                settings.CAMERA_CENTER_FRACTION_MAX,
            )
        )
        half_fov_rad = float(np.deg2rad(self._chassis.camera_hfov_deg * 0.5))
        focal_px = half_w / max(settings.SIM_MIN_RAY_TAN, float(np.tan(half_fov_rad)))
        virtual_horizon = min(
            float(self._frame_height) * settings.GROUND_HORIZON_RATIO,
            float(self._roi_y_start) - settings.GROUND_HORIZON_MIN_GAP_PX,
        )
        cam_h = self._chassis.camera_height_m
        scale_ratio = cam_h / max(settings.EPSILON_SAFE_DIV, settings.SIM_CAMERA_HEIGHT_M)

        roi_h = float(max(1, self._frame_height - self._roi_y_start))
        _, tl_v = settings.HOMOGRAPHY_SRC_TOP_LEFT_RATIO
        _, bl_v = settings.HOMOGRAPHY_SRC_BOTTOM_LEFT_RATIO
        v_far = float(self._roi_y_start) + tl_v * roi_h
        v_near = float(self._roi_y_start) + bl_v * roi_h

        dv_far = max(settings.GROUND_MIN_HORIZON_DELTA_PX, v_far - virtual_horizon)
        dv_near = max(settings.GROUND_MIN_HORIZON_DELTA_PX, v_near - virtual_horizon)

        half_w_m = settings.HOMOGRAPHY_DST_HALF_WIDTH_M * scale_ratio
        far_z_m = (cam_h * focal_px) / dv_far
        near_z_m = (cam_h * focal_px) / dv_near

        du_far = (half_w_m / max(settings.EPSILON_SAFE_DIV, cam_h)) * dv_far
        du_near = (half_w_m / max(settings.EPSILON_SAFE_DIV, cam_h)) * dv_near

        src_pts = np.array(
            [
                [cal_center_x - du_far, v_far],
                [cal_center_x + du_far, v_far],
                [cal_center_x + du_near, v_near],
                [cal_center_x - du_near, v_near],
            ],
            dtype=np.float32,
        )

        # Ground convention: X_ground = lateral right (+m), Y_ground = forward ahead (+m)
        dst_pts = np.array(
            [
                [-half_w_m, far_z_m],
                [half_w_m, far_z_m],
                [half_w_m, near_z_m],
                [-half_w_m, near_z_m],
            ],
            dtype=np.float32,
        )
        return cv2.getPerspectiveTransform(src_pts, dst_pts)

    def project_point(self, u_px: float, v_px: float) -> Tuple[float, float]:
        """Project a single camera pixel (u, v) into ground coordinates (X_lat_m, Y_fwd_m).

        input: u_px (float), v_px (float)
        output: tuple (x_ground_lat_m, y_ground_fwd_m) in meters relative to car center
        """
        pts = self.project_points([(u_px, v_px)])
        return pts[0]

    def project_points(
        self,
        pixel_points: List[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """Project a batch of camera pixels (u, v) into flat 2D ground coordinates (X_lat_m, Y_fwd_m).

        input: pixel_points (List[Tuple[float, float]])
        output: list of (x_ground_lat_m, y_ground_fwd_m) tuples in meters
        """
        if not pixel_points:
            return []
        arr = np.array(pixel_points, dtype=np.float64).reshape((-1, 1, 2))
        mapped = cv2.perspectiveTransform(arr, self._homography).reshape((-1, 2))
        result: List[Tuple[float, float]] = []
        for x_lat, y_fwd in mapped:
            clean_x = 0.0 if abs(float(x_lat)) < settings.EPSILON_SAFE_DIV else float(x_lat)
            safe_z = max(settings.GROUND_MIN_DZ_M, float(y_fwd))
            result.append((clean_x, safe_z))
        return result

    def project_for_controller(
        self,
        pixel_points: List[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """Project camera pixels into controller-ordered (z_forward_m, y_lateral_m) tuples.

        input: pixel_points (List[Tuple[float, float]])
        output: list of (z_forward_m, y_lateral_m) tuples for Pure Pursuit and slope math
        """
        ground_xy = self.project_points(pixel_points)
        return [(y_fwd, x_lat) for (x_lat, y_fwd) in ground_xy]
