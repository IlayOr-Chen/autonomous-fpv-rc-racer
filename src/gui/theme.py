"""Dark futuristic Tesla Autopilot / FSD Mission Control stylesheet and palette.

Description:
    Centralizes all GUI color hex tokens and Qt QSS styling rules so every
    dashboard widget shares a cohesive, high-contrast dark aerospace aesthetic
    without magic color strings scattered across widgets.
"""

BG_PRIMARY: str = "#090D16"
BG_PANEL: str = "#111827"
BG_CARD: str = "#182235"
BORDER_SUBTLE: str = "#26354D"
ACCENT_CYAN: str = "#22D3EE"
ACCENT_YELLOW: str = "#FACC15"
ACCENT_GREEN: str = "#10B981"
ACCENT_AMBER: str = "#F59E0B"
ACCENT_RED: str = "#EF4444"
ACCENT_RED_DARK: str = "#B91C1C"
TEXT_PRIMARY: str = "#F3F6FC"
TEXT_MUTED: str = "#94A3B8"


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
        background-color: #1F2C44;
    }}
    QPushButton:pressed {{
        background-color: #0E1726;
    }}
    QPushButton#ModeAutoButton {{
        background-color: #064E3B;
        border: 1px solid {ACCENT_GREEN};
        color: #ECFDF5;
        font-weight: 700;
    }}
    QPushButton#ModeManualButton {{
        background-color: #78350F;
        border: 1px solid {ACCENT_AMBER};
        color: #FFFBEB;
        font-weight: 700;
    }}
    QPushButton#RecordActiveButton {{
        background-color: #7F1D1D;
        border: 1px solid {ACCENT_RED};
        color: #FEF2F2;
        font-weight: 700;
    }}
    QPushButton#EmergencyStopButton {{
        background-color: {ACCENT_RED};
        border: 2px solid #FCA5A5;
        border-radius: 8px;
        color: #FFFFFF;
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
