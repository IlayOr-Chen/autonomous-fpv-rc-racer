"""Shared pytest fixtures generating synthetic light-mat and dark-mat FPV frames.

Description:
    Provides deterministic synthetic camera frames replicating both bright
    white track mats with black markings and dark asphalt mats with white
    markings, complete with classroom background clutter, adjacent track loops,
    and configurable straight/curved lane geometry for unit tests.
"""

from typing import Callable, Tuple

import cv2
import numpy as np
import pytest


def generate_synthetic_fpv_frame(
    width: int = 640,
    height: int = 480,
    road_luma: int = 215,
    line_luma: int = 20,
    curve_shift_px: float = 0.0,
    bottom_offset_px: float = 0.0,
    include_clutter: bool = True,
    include_adjacent_lane: bool = False,
    include_center_dashes: bool = True,
    drop_right_border: bool = False,
) -> np.ndarray:
    """Synthesize a realistic low-angle FPV camera image with configurable polarity.

    Description:
        Draws a classroom horizon in the upper half (optional clutter/shoes),
        a flat track mat in the lower half with solid left/right borders and
        dashed center line, optional neighboring track loop outside the lane,
        and smooth perspective narrowing toward the horizon.

    Args:
        width (int): Output image width in pixels.
        height (int): Output image height in pixels.
        road_luma (int): Grayscale intensity of the road mat surface (e.g. 215
            for white mat, 40 for dark asphalt mat).
        line_luma (int): Grayscale intensity of the lane markings (e.g. 20 for
            black lines, 235 for white lines).
        curve_shift_px (float): Horizontal displacement at top of ROI (<0 curves
            left, >0 curves right).
        bottom_offset_px (float): Horizontal lane offset at bottom of frame.
        include_clutter (bool): Draw high-contrast fake desks/shoes above horizon.
        include_adjacent_lane (bool): Draw a distracting neighboring lane far left.
        include_center_dashes (bool): Include dashed center line markings.
        drop_right_border (bool): Omit right border to simulate sharp hairpin occlusion.

    Returns:
        np.ndarray: Synthetic BGR uint8 camera frame (height x width x 3).
    """
    horizon_y = int(height * 0.50)
    frame = np.full((height, width, 3), 120, dtype=np.uint8)

    # Upper classroom background clutter (walls, desks, dark shoes)
    if include_clutter:
        frame[:horizon_y, :] = (165, 160, 155)
        cv2.rectangle(frame, (20, 30), (180, horizon_y - 10), (35, 35, 35), -1)
        cv2.rectangle(frame, (420, 60), (600, horizon_y - 5), (25, 25, 25), -1)
        cv2.line(frame, (0, horizon_y - 2), (width, horizon_y - 2), (40, 40, 40), 4)

    # Track mat surface below horizon
    frame[horizon_y:, :] = (road_luma, road_luma, road_luma)

    # Draw lane bottom-to-top with perspective narrowing
    num_steps = 80
    ys = np.linspace(height - 1, horizon_y + 8, num_steps)
    bottom_cx = width * 0.5 + bottom_offset_px
    bottom_hw = width * 0.34
    top_hw = width * 0.14

    left_pts = []
    right_pts = []
    center_pts = []

    for idx, y_val in enumerate(ys):
        t = float(idx) / float(num_steps - 1)
        cx = bottom_cx + curve_shift_px * (t ** 1.7)
        hw = bottom_hw * (1.0 - t) + top_hw * t
        y_int = int(round(y_val))
        left_pts.append((int(round(cx - hw)), y_int))
        right_pts.append((int(round(cx + hw)), y_int))
        center_pts.append((int(round(cx)), y_int))

    line_color = (line_luma, line_luma, line_luma)
    cv2.polylines(frame, [np.array(left_pts, dtype=np.int32)], False, line_color, 7, cv2.LINE_AA)
    if not drop_right_border:
        cv2.polylines(frame, [np.array(right_pts, dtype=np.int32)], False, line_color, 7, cv2.LINE_AA)

    if include_center_dashes:
        dash_len = 5
        gap_len = 5
        for start in range(0, len(center_pts) - dash_len, dash_len + gap_len):
            seg = np.array(center_pts[start : start + dash_len], dtype=np.int32)
            cv2.polylines(frame, [seg], False, line_color, 8, cv2.LINE_AA)

    # Optional distracting adjacent track loop far to the left
    if include_adjacent_lane:
        adj_pts = [
            (max(5, int(round(width * 0.04 + 12 * (i / 40.0)))), int(round(horizon_y + 15 + i * 3.5)))
            for i in range(40)
        ]
        cv2.polylines(frame, [np.array(adj_pts, dtype=np.int32)], False, line_color, 8, cv2.LINE_AA)

    return frame


@pytest.fixture
def frame_factory() -> Callable[..., np.ndarray]:
    """Expose ``generate_synthetic_fpv_frame`` as a reusable pytest fixture.

    Description:
        Allows vision and integration tests to create arbitrary light/dark,
        straight/curved, cluttered FPV test images cleanly.

    Args:
        None.

    Returns:
        Callable[..., np.ndarray]: Synthetic FPV frame generator function.
    """
    return generate_synthetic_fpv_frame


@pytest.fixture
def white_mat_straight_frame() -> np.ndarray:
    """Provide a standard white-mat / black-lines straight FPV frame.

    Description:
        Represents the classroom white track mat with dark borders and dashes.

    Args:
        None.

    Returns:
        np.ndarray: 640x480 synthetic BGR frame.
    """
    return generate_synthetic_fpv_frame(road_luma=215, line_luma=20, curve_shift_px=0.0)


@pytest.fixture
def dark_mat_straight_frame() -> np.ndarray:
    """Provide a standard dark-asphalt / white-lines straight FPV frame.

    Description:
        Represents an inverted dark track mat with bright white borders and dashes.

    Args:
        None.

    Returns:
        np.ndarray: 640x480 synthetic BGR frame.
    """
    return generate_synthetic_fpv_frame(road_luma=38, line_luma=235, curve_shift_px=0.0)
