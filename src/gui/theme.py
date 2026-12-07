"""Dark futuristic Tesla Autopilot / FSD Mission Control stylesheet and palette.

Description:
    Centralizes all GUI color hex tokens, Qt layout spacings, custom QPainter
    gauge geometry constants, and Qt QSS styling rules so every dashboard
    widget shares a cohesive, high-contrast dark aerospace aesthetic without
    magic color strings or layout literals scattered across widgets.
"""

# ==============================================================================
# COLOR PALETTE TOKENS
# ==============================================================================
BG_PRIMARY: str = "#090D16"
BG_PANEL: str = "#111827"
BG_CARD: str = "#182235"
BG_VIEWPORT: str = "#05080F"
BG_BUTTON_HOVER: str = "#1F2C44"
BG_BUTTON_PRESSED: str = "#0E1726"
BG_MODE_AUTO: str = "#064E3B"
BG_MODE_MANUAL: str = "#78350F"
BG_MODE_STOP: str = "#7F1D1D"
BORDER_SUBTLE: str = "#26354D"
BORDER_ESTOP: str = "#FCA5A5"
ACCENT_CYAN: str = "#22D3EE"
ACCENT_YELLOW: str = "#FACC15"
ACCENT_GREEN: str = "#10B981"
ACCENT_AMBER: str = "#F59E0B"
ACCENT_RED: str = "#EF4444"
ACCENT_RED_DARK: str = "#B91C1C"
TEXT_PRIMARY: str = "#F3F6FC"
TEXT_MUTED: str = "#94A3B8"
TEXT_WHITE: str = "#FFFFFF"
TEXT_MODE_AUTO: str = "#ECFDF5"
TEXT_MODE_MANUAL: str = "#FFFBEB"
TEXT_MODE_STOP: str = "#FEF2F2"
STEERING_SPOKE_COLOR: str = "#CBD5E1"

# ==============================================================================
# LAYOUT MARGINS, SPACINGS & CUSTOM GAUGE GEOMETRY CONSTANTS
# ==============================================================================
WINDOW_MARGIN_PX: int = 12
WINDOW_SPACING_PX: int = 12
LEFT_COL_SPACING_PX: int = 10
BAR_MARGIN_H_PX: int = 10
BAR_MARGIN_V_PX: int = 8
BAR_SPACING_PX: int = 8
VIDEO_FRAME_MARGIN_PX: int = 6
SIDEBAR_RIGHT_MARGIN_PX: int = 4
SIDEBAR_SPACING_PX: int = 10
CARD_MARGIN_H_PX: int = 12
CARD_MARGIN_V_PX: int = 10
CARD_SPACING_TIGHT_PX: int = 6
CARD_SPACING_NORMAL_PX: int = 8
METRIC_GRID_H_SPACING_PX: int = 10
METRIC_GRID_V_SPACING_PX: int = 6
METRIC_CELL_MARGIN_H_PX: int = 6
METRIC_CELL_MARGIN_V_PX: int = 4
GAUGE_ROW_SPACING_PX: int = 10
POLARITY_COMBO_MIN_CHARS: int = 14

# Custom QPainter steering wheel & speedometer constants
WHEEL_RADIUS_RATIO: float = 0.40
WHEEL_HALO_PEN_WIDTH_PX: int = 3
WHEEL_HALO_EXTRA_RADIUS_PX: float = 7.0
WHEEL_RIM_PEN_WIDTH_PX: int = 9
WHEEL_SPOKE_PEN_WIDTH_PX: int = 7
WHEEL_SPOKE_RIM_INSET_PX: float = 4.0
WHEEL_SPOKE_HUB_OFFSET_PX: float = 12.0
WHEEL_MARKER_PEN_WIDTH_PX: int = 9
WHEEL_MARKER_INNER_LEN_PX: float = 7.0
WHEEL_HUB_RADIUS_PX: float = 16.0

SPEEDO_MARGIN_PX: float = 16.0
QT_ANGLE_UNIT_SCALE: int = 16
SPEEDO_START_ANGLE_DEG: int = 210
SPEEDO_FULL_SPAN_DEG: int = -240
SPEEDO_ARC_PEN_WIDTH_PX: int = 10
SPEEDO_HIGH_SPEED_RATIO: float = 0.70
SPEEDO_VALUE_FONT_PT: int = 18
SPEEDO_SUBLABEL_FONT_PT: int = 8
SPEEDO_SUBLABEL_Y_RATIO: float = 0.64
SPEEDO_SUBLABEL_HEIGHT_PX: float = 22.0


def build_mission_control_stylesheet() -> str:
    """Build the global PyQt6 QSS stylesheet for the Tesla Mission Control UI.

    Description:
        Styles windows, cards, buttons, Emergency Stop CTA, recording button,
        combo boxes, checkboxes, scroll areas, and futuristic cyan sliders.

    Args:
        None.

    Returns:
        str: Complete Qt Style Sheet string.
    """
    return f"""
    QMainWindow, QWidget {{
        background-color: {BG_PRIMARY};
        color: {TEXT_PRIMARY};
        font-family: "Segoe UI", "Inter", "Arial", sans-serif;
        font-size: 12px;
    }}
    QFrame#Card {{
        background-color: {BG_PANEL};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 10px;
    }}
    QLabel#SectionTitle {{
        color: {ACCENT_CYAN};
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.2px;
        background: transparent;
    }}
    QLabel#MetricValue {{
        color: {TEXT_PRIMARY};
        font-size: 20px;
        font-weight: 700;
        background: transparent;
    }}
    QLabel#MetricLabel {{
        color: {TEXT_MUTED};
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 0.8px;
        background: transparent;
    }}
    QPushButton {{
        background-color: {BG_CARD};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 6px;
        padding: 7px 12px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        border-color: {ACCENT_CYAN};
        background-color: {BG_BUTTON_HOVER};
    }}
    QPushButton:pressed {{
        background-color: {BG_BUTTON_PRESSED};
    }}
    QPushButton#ModeAutoButton {{
        background-color: {BG_MODE_AUTO};
        border: 1px solid {ACCENT_GREEN};
        color: {TEXT_MODE_AUTO};
        font-weight: 700;
    }}
    QPushButton#ModeManualButton {{
        background-color: {BG_MODE_MANUAL};
        border: 1px solid {ACCENT_AMBER};
        color: {TEXT_MODE_MANUAL};
        font-weight: 700;
    }}
    QPushButton#RecordActiveButton {{
        background-color: {BG_MODE_STOP};
        border: 1px solid {ACCENT_RED};
        color: {TEXT_MODE_STOP};
        font-weight: 700;
    }}
    QPushButton#EmergencyStopButton {{
        background-color: {ACCENT_RED};
        border: 2px solid {BORDER_ESTOP};
        border-radius: 8px;
        color: {TEXT_WHITE};
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 1.0px;
        padding: 10px 16px;
    }}
    QPushButton#EmergencyStopButton:hover {{
        background-color: {ACCENT_RED_DARK};
    }}
    QComboBox, QLineEdit {{
        background-color: {BG_CARD};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 6px;
        padding: 5px 8px;
    }}
    QComboBox::drop-down {{
        border: none;
        width: 20px;
    }}
    QCheckBox {{
        spacing: 6px;
        color: {TEXT_PRIMARY};
        background: transparent;
    }}
    QSlider::groove:horizontal {{
        height: 5px;
        background: {BORDER_SUBTLE};
        border-radius: 2px;
    }}
    QSlider::sub-page:horizontal {{
        background: {ACCENT_CYAN};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {TEXT_PRIMARY};
        border: 2px solid {ACCENT_CYAN};
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 7px;
    }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    """
