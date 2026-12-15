"""Visual track theme definitions proving color-agnostic vision invariance.

Description:
    Defines selectable indoor track surface color palettes (White Mat with
    Black Lines, Dark Asphalt with White Lines, and High-Contrast Gray) so the
    FPV simulator can validate that the exact same computer-vision code drives
    identically across unseen track mats.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

from src.config import settings


@dataclass(frozen=True)
class TrackTheme:
    """Immutable color palette (OpenCV BGR) for one simulator track surface.

    Description:
        Specifies mat surface color, lane marking color, classroom floor color
        outside the mat, room wall/ceiling backdrop colors, and expected
        automatic polarity label for verification tests.

    Args:
        name (str): Human-readable theme identifier matching ``settings``.
        mat_bgr (Tuple[int, int, int]): Road track mat surface color (BGR).
        line_bgr (Tuple[int, int, int]): Solid border and dashed center line color (BGR).
        floor_bgr (Tuple[int, int, int]): Surrounding room floor color outside mat (BGR).
        wall_upper_bgr (Tuple[int, int, int]): Upper classroom wall backdrop color (BGR).
        wall_lower_bgr (Tuple[int, int, int]): Lower wall/desk horizon band color (BGR).
        expected_polarity (str): Ground-truth polarity string expected from AUTO detection.
    """

    name: str
    mat_bgr: Tuple[int, int, int]
    line_bgr: Tuple[int, int, int]
    floor_bgr: Tuple[int, int, int]
    wall_upper_bgr: Tuple[int, int, int]
    wall_lower_bgr: Tuple[int, int, int]
    expected_polarity: str


TRACK_THEMES: Dict[str, TrackTheme] = {
    settings.SIM_THEME_WHITE_MAT: TrackTheme(
        name=settings.SIM_THEME_WHITE_MAT,
        mat_bgr=(224, 226, 228),
        line_bgr=(22, 24, 26),
        floor_bgr=(82, 78, 74),
        wall_upper_bgr=(152, 148, 142),
        wall_lower_bgr=(112, 108, 102),
        expected_polarity=settings.POLARITY_DARK_ON_LIGHT,
    ),
    settings.SIM_THEME_DARK_ASPHALT: TrackTheme(
        name=settings.SIM_THEME_DARK_ASPHALT,
        mat_bgr=(40, 42, 46),
        line_bgr=(238, 240, 244),
        floor_bgr=(162, 158, 152),
        wall_upper_bgr=(140, 142, 148),
        wall_lower_bgr=(108, 110, 116),
        expected_polarity=settings.POLARITY_LIGHT_ON_DARK,
    ),
    settings.SIM_THEME_HIGH_CONTRAST_GRAY: TrackTheme(
        name=settings.SIM_THEME_HIGH_CONTRAST_GRAY,
        mat_bgr=(168, 170, 174),
        line_bgr=(18, 20, 22),
        floor_bgr=(64, 62, 60),
        wall_upper_bgr=(136, 134, 132),
        wall_lower_bgr=(96, 94, 92),
        expected_polarity=settings.POLARITY_DARK_ON_LIGHT,
    ),
    settings.SIM_THEME_PINK_MAT: TrackTheme(
        name=settings.SIM_THEME_PINK_MAT,
        mat_bgr=settings.SIM_THEME_PINK_MAT_BGR,
        line_bgr=settings.SIM_THEME_PINK_LINE_BGR,
        floor_bgr=settings.SIM_THEME_PINK_FLOOR_BGR,
        wall_upper_bgr=settings.SIM_THEME_PINK_WALL_UPPER_BGR,
        wall_lower_bgr=settings.SIM_THEME_PINK_WALL_LOWER_BGR,
        expected_polarity=settings.POLARITY_DARK_ON_LIGHT,
    ),
    settings.SIM_THEME_PINK_MINI_RC: TrackTheme(
        name=settings.SIM_THEME_PINK_MINI_RC,
        mat_bgr=settings.SIM_THEME_PINK_MAT_BGR,
        line_bgr=settings.SIM_THEME_PINK_LINE_BGR,
        floor_bgr=settings.SIM_THEME_PINK_FLOOR_BGR,
        wall_upper_bgr=settings.SIM_THEME_PINK_WALL_UPPER_BGR,
        wall_lower_bgr=settings.SIM_THEME_PINK_WALL_LOWER_BGR,
        expected_polarity=settings.POLARITY_DARK_ON_LIGHT,
    ),
    settings.SIM_THEME_F1_GRAND_PRIX: TrackTheme(
        name=settings.SIM_THEME_F1_GRAND_PRIX,
        mat_bgr=settings.SIM_THEME_F1_MAT_BGR,
        line_bgr=settings.SIM_THEME_F1_LINE_BGR,
        floor_bgr=settings.SIM_THEME_F1_GRASS_BGR,
        wall_upper_bgr=settings.SIM_THEME_F1_SKY_TOP_BGR,
        wall_lower_bgr=settings.SIM_THEME_F1_SKY_HORIZON_BGR,
        expected_polarity=settings.POLARITY_LIGHT_ON_DARK,
    ),
}


def get_theme(theme_name: str) -> TrackTheme:
    """Retrieve a TrackTheme by its canonical settings name.

    Description:
        Validates ``theme_name`` against ``TRACK_THEMES`` and raises ValueError
        for unknown themes.

    Args:
        theme_name (str): One of ``settings.SIM_AVAILABLE_THEMES``.

    Returns:
        TrackTheme: Matching color palette definition.
    """
    if theme_name not in TRACK_THEMES:
        raise ValueError(
            f"Unknown track theme '{theme_name}'. Available: {list(TRACK_THEMES.keys())}"
        )
    return TRACK_THEMES[theme_name]
