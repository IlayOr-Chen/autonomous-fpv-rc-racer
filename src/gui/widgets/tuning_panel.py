"""Master Drive Speed card (Tab 1) and Advanced Engineering Tuning panel (Tab 2).

Description:
    Provides two clean, complementary GUI panels enforcing KISS usability:
      1. ``MasterSpeedPanel``: One prominent ``DRIVE SPEED`` slider (20%–100%)
         plus 4 one-click presets (Slow 40%, Normal 65%, Fast 85%, Turbo 100%)
         that proportionally scale ``target_cruise_speed_pct``,
         ``max_straight_speed_pct``, and ``min_curve_speed_pct`` under the hood.
      2. ``TuningPanel``: Full engineering calibration controls (Polarity, ROI
         Horizon, PID Kp/Ki/Kd, Curve FF, Max Straight Spd, Min Curve Spd,
         Contrast Offset, and Save/Load/Defaults) with plain-English hover
         tooltips on every single control.
"""

from typing import Callable, Dict, Optional, Tuple

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from src.config import ProfileManager, TunableProfile, settings
from src.gui import theme


def compute_master_scaled_speeds(master_speed_pct: float) -> Tuple[float, float, float]:
    """Proportionally scale cruise, straightaway, and curve speeds from one master setting.

    Description:
        Translates a single intuitive ``DRIVE SPEED`` percentage in [20, 100]%
        into a validated ``(target_cruise_speed_pct, max_straight_speed_pct,
        min_curve_speed_pct)`` triple so regular users can speed up or slow
        down the car in one click without manually juggling three sliders.

    Args:
        master_speed_pct (float): Desired master drive speed in [20.0, 100.0]%.

    Returns:
        Tuple[float, float, float]:
            ``(target_cruise_speed_pct, max_straight_speed_pct, min_curve_speed_pct)``.
    """
    cruise = max(
        settings.MIN_TARGET_CRUISE_SPEED_PCT,
        min(settings.MAX_TARGET_CRUISE_SPEED_PCT, float(master_speed_pct)),
    )
    max_straight = min(
        settings.SPEED_PERCENT_MAX,
        max(cruise, round(cruise * settings.MASTER_SPEED_STRAIGHT_RATIO)),
    )
    raw_min_curve = round(cruise * settings.MASTER_SPEED_CURVE_RATIO)
    min_curve = max(
        settings.MASTER_SPEED_MIN_CURVE_FLOOR_PCT,
        min(
            min(cruise, settings.MASTER_SPEED_MIN_CURVE_CAP_PCT),
            float(raw_min_curve),
        ),
    )
    return (float(cruise), float(max_straight), float(min_curve))


def compute_real_master_scaled_speeds(
    master_speed_pct: float,
) -> Tuple[float, float, float, float]:
    """Scale physical mini-RC cruise, straightaway boost, curve floor, and corner cap from Master Speed.

    input: master_speed_pct (float) desired drive speed percentage in [20.0, 100.0]
    output: tuple of (real_cruise_pct, real_max_straight_pct, real_min_curve_pct, real_corner_cap_pct)
    """
    cruise = max(
        settings.MIN_TARGET_CRUISE_SPEED_PCT,
        min(settings.MAX_TARGET_CRUISE_SPEED_PCT, float(master_speed_pct)),
    )
    max_straight = min(
        settings.SPEED_PERCENT_MAX,
        max(cruise, round(cruise * settings.REAL_MASTER_STRAIGHT_RATIO)),
    )
    min_curve = max(
        settings.REAL_MASTER_MIN_CURVE_FLOOR_PCT,
        min(
            min(cruise, settings.REAL_MASTER_MIN_CURVE_CAP_PCT),
            float(round(cruise * settings.REAL_MASTER_CURVE_RATIO)),
        ),
    )
    corner_cap = max(
        max(min_curve, settings.REAL_MASTER_CORNER_CAP_FLOOR_PCT),
        min(
            min(max_straight, settings.REAL_MASTER_CORNER_CAP_MAX_PCT),
            float(round(cruise * settings.REAL_MASTER_CORNER_CAP_RATIO)),
        ),
    )
    return (float(cruise), float(max_straight), float(min_curve), float(corner_cap))


class MasterSpeedPanel(QFrame):
    """Single prominent Master Drive Speed slider with 4 one-click speed presets.

    Description:
        Placed on Tab 1 (``Control``) so non-CS students and demo operators can
        adjust overall vehicle speed effortlessly with one slider or one click
        (``Slow 40%``, ``Normal 65%``, ``Fast 85%``, ``Turbo 100%``).
    """

    master_speed_changed = pyqtSignal(int)

    def __init__(self, initial_speed_pct: float = settings.DEFAULT_TARGET_CRUISE_SPEED_PCT) -> None:
        """Build the Master Drive Speed slider and 4 preset buttons.

        Description:
            Initializes the slider within ``[SLIDER_CRUISE_SPD_MIN,
            SLIDER_CRUISE_SPD_MAX]`` and connects all preset buttons cleanly.

        Args:
            initial_speed_pct (float): Initial drive speed percentage.

        Returns:
            None.
        """
        super().__init__()
        self.setObjectName("Card")
        self._suppress_emit: bool = False
        self._preset_buttons: Dict[int, QPushButton] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
        )
        layout.setSpacing(theme.CARD_SPACING_NORMAL_PX)

        header = QHBoxLayout()
        title = QLabel("DRIVE SPEED")
        title.setObjectName("SectionTitle")
        self._value_lbl = QLabel(f"{int(round(initial_speed_pct))}%")
        self._value_lbl.setStyleSheet(
            f"color: {theme.ACCENT_YELLOW}; font-size: 15px; font-weight: 800; background: transparent;"
        )
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self._value_lbl)
        layout.addLayout(header)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(settings.SLIDER_CRUISE_SPD_MIN)
        self._slider.setMaximum(settings.SLIDER_CRUISE_SPD_MAX)
        self._slider.setValue(int(round(initial_speed_pct)))
        self._slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._slider.setToolTip(
            "Controls overall driving speed by automatically scaling cruise, straightaway, and curve speeds."
        )
        self._slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self._slider)

        presets_row = QHBoxLayout()
        presets_row.setSpacing(theme.CARD_SPACING_TIGHT_PX)
        for label, pct in settings.MASTER_SPEED_PRESETS:
            btn = QPushButton(f"{label}\n{pct}%")
            btn.setObjectName("PresetButton")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(f"Set Master Drive Speed immediately to {pct}% ({label} pace).")
            btn.clicked.connect(lambda _checked=False, target=pct: self.set_master_speed(target, emit=True))
            presets_row.addWidget(btn)
            self._preset_buttons[pct] = btn
        layout.addLayout(presets_row)

        self._refresh_preset_highlights(int(round(initial_speed_pct)))

    @property
    def speed_value(self) -> int:
        """Return the current integer Master Drive Speed percentage.

        Description:
            Exposed for telemetry inspection and automated GUI tests.

        Args:
            None.

        Returns:
            int: Current Master Drive Speed in [20, 100]%.
        """
        return int(self._slider.value())

    def set_master_speed(self, speed_pct: int, emit: bool = False) -> None:
        """Update the Master Drive Speed slider and preset highlight programmatically.

        Description:
            Allows preset buttons or Tab 2 profile loads to synchronize the
            Master Drive Speed display cleanly without feedback loops.

        Args:
            speed_pct (int): Target speed percentage in [20, 100]%.
            emit (bool): When True, emits ``master_speed_changed`` to update control.

        Returns:
            None.
        """
        clamped = max(
            settings.SLIDER_CRUISE_SPD_MIN,
            min(settings.SLIDER_CRUISE_SPD_MAX, int(round(speed_pct))),
        )
        self._suppress_emit = not emit
        try:
            self._slider.setValue(clamped)
            self._value_lbl.setText(f"{clamped}%")
            self._refresh_preset_highlights(clamped)
        finally:
            self._suppress_emit = False
        if emit:
            self.master_speed_changed.emit(clamped)

    def _on_slider_changed(self, value: int) -> None:
        """Handle live slider drags by updating label, presets, and emitting signal.

        Description:
            Suppresses re-entrant signal emissions during programmatic syncs.

        Args:
            value (int): New integer slider value.

        Returns:
            None.
        """
        self._value_lbl.setText(f"{value}%")
        self._refresh_preset_highlights(value)
        if not self._suppress_emit:
            self.master_speed_changed.emit(value)

    def _refresh_preset_highlights(self, active_pct: int) -> None:
        """Highlight whichever preset button matches ``active_pct`` exactly.

        Description:
            Applies ``PresetActiveButton`` styling to the active preset and
            standard ``PresetButton`` styling to the rest.

        Args:
            active_pct (int): Currently selected Master Drive Speed percentage.

        Returns:
            None.
        """
        for pct, btn in self._preset_buttons.items():
            btn.setObjectName("PresetActiveButton" if pct == active_pct else "PresetButton")
            style = btn.style()
            if style is not None:
                style.unpolish(btn)
                style.polish(btn)


class TuningPanel(QFrame):
    """Engineering calibration card (Tab 2) with tooltips and JSON persistence.

    Description:
        Hosts fine-grained vision and PID calibration controls (`Polarity`,
        `ROI Horizon`, `PID Kp/Ki/Kd`, `Curve FF`, `Max Straight Spd`,
        `Min Curve Spd`, `Contrast Offset`) with plain-English tooltips and
        Save/Load/Defaults profile buttons.
    """

    profile_changed = pyqtSignal(object)
    status_message = pyqtSignal(str)

    def __init__(self, initial_profile: Optional[TunableProfile] = None) -> None:
        """Construct advanced tuning sliders with tooltips and persistence buttons.

        Description:
            Initializes every slider strictly from ``settings`` bounds and
            synchronizes visual handles to ``initial_profile``.

        Args:
            initial_profile (Optional[TunableProfile]): Starting parameter profile.

        Returns:
            None.
        """
        super().__init__()
        self.setObjectName("Card")
        self._suppress_emit: bool = False
        self._adaptive_block_size: int = settings.DEFAULT_ADAPTIVE_BLOCK_SIZE
        self._target_cruise_speed_pct: float = settings.DEFAULT_TARGET_CRUISE_SPEED_PCT
        self._stanley_heading_gain: float = settings.DEFAULT_STANLEY_HEADING_GAIN
        self._stanley_cte_gain: float = settings.DEFAULT_STANLEY_CTE_GAIN
        self._pure_pursuit_gain: float = settings.DEFAULT_PURE_PURSUIT_GAIN
        self._throttle_min_move_rev: int = settings.THROTTLE_BYTE_MIN_REV
        self._sim_latency_ms: float = settings.DEFAULT_SIM_LATENCY_MS
        self._enable_auto_reverse_recovery: bool = settings.DEFAULT_ENABLE_AUTO_REVERSE_RECOVERY
        self._real_car_roi_top_ratio: float = settings.DEFAULT_REAL_CAR_ROI_TOP_RATIO
        self._real_wheelbase_m: float = settings.REAL_CAR_WHEELBASE_M
        self._real_max_straight_speed_pct: float = settings.DEFAULT_REAL_MAX_STRAIGHT_SPEED_PCT
        self._real_target_cruise_speed_pct: float = settings.DEFAULT_REAL_TARGET_CRUISE_SPEED_PCT
        self._real_min_curve_speed_pct: float = settings.DEFAULT_REAL_MIN_CURVE_SPEED_PCT
        self._real_max_safe_corner_speed_pct: float = settings.DEFAULT_REAL_MAX_SAFE_CORNER_SPEED_PCT

        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
        )
        layout.setSpacing(theme.CARD_SPACING_TIGHT_PX)

        title = QLabel("ADVANCED VISION & PID TUNING")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        # Polarity mode selector
        pol_row = QHBoxLayout()
        pol_lbl = QLabel("Polarity")
        pol_lbl.setStyleSheet(f"color: {theme.TEXT_MUTED}; background: transparent;")
        self._polarity_combo = QComboBox()
        self._polarity_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._polarity_combo.setMinimumContentsLength(theme.POLARITY_COMBO_MIN_CHARS)
        self._polarity_combo.setToolTip(
            "Choose AUTO to detect dark or bright lines automatically, or lock a track mat color polarity."
        )
        for mode in settings.VALID_POLARITY_MODES:
            self._polarity_combo.addItem(mode)
        self._polarity_combo.currentTextChanged.connect(self._on_any_control_changed)
        pol_row.addWidget(pol_lbl)
        pol_row.addWidget(self._polarity_combo, stretch=1)
        layout.addLayout(pol_row)

        # Engineering sliders with plain-English hover tooltips
        dec_scale = settings.SLIDER_DECIMAL_SCALE
        self._roi_slider, self._roi_lbl = self._add_slider(
            layout,
            "ROI Horizon",
            settings.SLIDER_ROI_MIN_PCT,
            settings.SLIDER_ROI_MAX_PCT,
            settings.SLIDER_ROI_DEFAULT_PCT,
            lambda v: f"{v}%",
            "Crops the top portion of the camera view to ignore classroom clutter, walls, and distant curves.",
        )
        self._kp_slider, self._kp_lbl = self._add_slider(
            layout,
            "PID Kp",
            settings.SLIDER_KP_MIN,
            settings.SLIDER_KP_MAX,
            settings.SLIDER_KP_DEFAULT,
            lambda v: f"{v:.1f}",
            "Controls how strongly the steering wheel corrects when the car drifts away from the yellow center line.",
        )
        self._ki_slider, self._ki_lbl = self._add_slider(
            layout,
            "PID Ki",
            settings.SLIDER_KI_MIN_TENTHS,
            settings.SLIDER_KI_MAX_TENTHS,
            settings.SLIDER_KI_DEFAULT_TENTHS,
            lambda v: f"{v / dec_scale:.1f}",
            "Slowly removes persistent side-to-side steering drift on long sweeping corners.",
        )
        self._kd_slider, self._kd_lbl = self._add_slider(
            layout,
            "PID Kd",
            settings.SLIDER_KD_MIN_TENTHS,
            settings.SLIDER_KD_MAX_TENTHS,
            settings.SLIDER_KD_DEFAULT_TENTHS,
            lambda v: f"{v / dec_scale:.1f}",
            "Damps quick steering swings to stop zigzagging and smooth out corner exits.",
        )
        self._ff_slider, self._ff_lbl = self._add_slider(
            layout,
            "Curve FF",
            settings.SLIDER_FF_MIN,
            settings.SLIDER_FF_MAX,
            settings.SLIDER_FF_DEFAULT,
            lambda v: f"{v:.1f}",
            "Adds proactive early steering as a sharp turn or hairpin enters the near-to-mid camera view.",
        )
        self._max_spd_slider, self._max_spd_lbl = self._add_slider(
            layout,
            "Max Straight Spd",
            settings.SLIDER_MAX_SPD_MIN,
            settings.SLIDER_MAX_SPD_MAX,
            settings.SLIDER_MAX_SPD_DEFAULT,
            lambda v: f"{v}%",
            "Sets the highest forward speed allowed on clear straightaways.",
        )
        self._min_spd_slider, self._min_spd_lbl = self._add_slider(
            layout,
            "Min Curve Spd",
            settings.SLIDER_MIN_SPD_MIN,
            settings.SLIDER_MIN_SPD_MAX,
            settings.SLIDER_MIN_SPD_DEFAULT,
            lambda v: f"{v}%",
            "Sets the minimum cornering speed used inside sharp 90-degree turns and U-turn hairpins.",
        )
        self._contrast_slider, self._contrast_lbl = self._add_slider(
            layout,
            "Contrast Offset",
            settings.SLIDER_CONTRAST_MIN,
            settings.SLIDER_CONTRAST_MAX,
            settings.SLIDER_CONTRAST_DEFAULT,
            lambda v: f"{v:.1f}",
            "Adjusts how strongly lane lines must stand out from the road surface to filter floor glare.",
        )
        self._trim_slider, self._trim_lbl = self._add_slider(
            layout,
            "Steering Trim",
            settings.SLIDER_TRIM_MIN,
            settings.SLIDER_TRIM_MAX,
            settings.SLIDER_TRIM_DEFAULT,
            lambda v: f"{v:+d}",
            "Shifts the physical RC car's center steering byte (-20 to +20) to eliminate straight-line mechanical pull.",
        )
        self._max_range_slider, self._max_range_lbl = self._add_slider(
            layout,
            "Hardware Max Turn Range",
            settings.SLIDER_MAX_RANGE_MIN,
            settings.SLIDER_MAX_RANGE_MAX,
            settings.SLIDER_MAX_RANGE_DEFAULT,
            lambda v: (
                f"±{v} (0x{max(settings.UDP_BYTE_MIN, settings.STEERING_BYTE_CENTER - v):02X}"
                f"..0x{min(settings.UDP_BYTE_MAX, settings.STEERING_BYTE_CENTER + v):02X})"
            ),
            "Expands hardware UDP max steering byte range around 0x80 (default ±64 = 0x40..0xC0, up to ±127 = 0x01..0xFF) for tight 90° turns.",
        )
        self._steer_norm_left_slider, self._steer_norm_left_lbl = self._add_slider(
            layout,
            "Steer Normal Left",
            settings.SLIDER_STEER_NORMAL_MIN,
            settings.SLIDER_STEER_NORMAL_MAX,
            settings.DEFAULT_STEERING_NORMAL_LEFT,
            lambda v: f"-{v}",
            "Gentle left steering span up to the knee point for calm straightaway corrections.",
        )
        self._steer_norm_right_slider, self._steer_norm_right_lbl = self._add_slider(
            layout,
            "Steer Normal Right",
            settings.SLIDER_STEER_NORMAL_MIN,
            settings.SLIDER_STEER_NORMAL_MAX,
            settings.DEFAULT_STEERING_NORMAL_RIGHT,
            lambda v: f"+{v}",
            "Gentle right steering span up to the knee point for asymmetric left/right tuning.",
        )
        self._steer_max_left_slider, self._steer_max_left_lbl = self._add_slider(
            layout,
            "Steer Max Left (Hairpin)",
            settings.SLIDER_STEER_NORMAL_MIN,
            settings.SLIDER_STEER_NORMAL_MAX,
            settings.DEFAULT_STEERING_MAX_LEFT,
            lambda v: f"-{v}",
            "Full hairpin left lock byte span engaged past the steering knee threshold.",
        )
        self._steer_max_right_slider, self._steer_max_right_lbl = self._add_slider(
            layout,
            "Steer Max Right (Hairpin)",
            settings.SLIDER_STEER_NORMAL_MIN,
            settings.SLIDER_STEER_NORMAL_MAX,
            settings.DEFAULT_STEERING_MAX_RIGHT,
            lambda v: f"+{v}",
            "Full hairpin right lock byte span engaged past the steering knee threshold.",
        )
        self._steer_knee_slider, self._steer_knee_lbl = self._add_slider(
            layout,
            "Steering Knee",
            settings.SLIDER_STEER_KNEE_MIN_PCT,
            settings.SLIDER_STEER_KNEE_MAX_PCT,
            settings.SLIDER_STEER_KNEE_DEFAULT_PCT,
            lambda v: f"{v}%",
            "Deflection fraction where smooth steering transitions into full hairpin lock.",
        )
        self._motor_floor_slider, self._motor_floor_lbl = self._add_slider(
            layout,
            "Motor Floor (Fwd)",
            settings.SLIDER_THROTTLE_FLOOR_MIN,
            settings.SLIDER_THROTTLE_FLOOR_MAX,
            settings.THROTTLE_BYTE_MIN_FWD,
            lambda v: f"0x{v:02X} (+{v - settings.THROTTLE_BYTE_STOP})",
            "Minimum forward UDP throttle byte overcoming motor static friction in slow corners.",
        )
        self._motor_cap_slider, self._motor_cap_lbl = self._add_slider(
            layout,
            "Motor Cap (Traction)",
            settings.SLIDER_THROTTLE_CEIL_MIN,
            settings.SLIDER_THROTTLE_CEIL_MAX,
            settings.THROTTLE_BYTE_MAX_FWD,
            lambda v: f"0x{v:02X} (+{v - settings.THROTTLE_BYTE_STOP})",
            "Traction-safe hardware throttle ceiling preventing wheel spin on smooth racing mats.",
        )
        self._cam_offset_slider, self._cam_offset_lbl = self._add_slider(
            layout,
            "Camera Center Offset",
            settings.SLIDER_CAM_OFFSET_MIN,
            settings.SLIDER_CAM_OFFSET_MAX,
            settings.SLIDER_CAM_OFFSET_DEFAULT,
            lambda v: f"{v:+d}%",
            "Compensates if the bumper camera is mounted slightly left or right of the chassis centerline (-15% to +15%).",
        )
        self._latency_slider, self._latency_lbl = self._add_slider(
            layout,
            "Real-Car Latency Comp",
            settings.SLIDER_LATENCY_MIN_MS,
            settings.SLIDER_LATENCY_MAX_MS,
            int(round(settings.DEFAULT_REAL_CAR_LATENCY_MS)),
            lambda v: f"{v} ms",
            "Projects the real RC car pose forward across RTSP+CV+UDP delay (default 170 ms on hardware).",
        )
        self._invert_steer_chk = QCheckBox("Invert Hardware Steering")
        self._invert_steer_chk.setChecked(settings.DEFAULT_INVERT_STEERING)
        self._invert_steer_chk.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._invert_steer_chk.setToolTip(
            "Mirrors left/right UDP steering bytes if the physical RC car's steering servo is wired reversed."
        )
        self._invert_steer_chk.toggled.connect(self._on_any_control_changed)
        layout.addWidget(self._invert_steer_chk)

        # Save / Load / Reset buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(theme.CARD_SPACING_TIGHT_PX)
        self._save_btn = QPushButton("Save Config")
        self._load_btn = QPushButton("Load Config")
        self._reset_btn = QPushButton("Defaults")
        self._save_btn.setToolTip("Save current vision and control parameters to config/default_profile.json.")
        self._load_btn.setToolTip("Reload previously saved parameters from config/default_profile.json.")
        self._reset_btn.setToolTip("Restore factory calibrated defaults for all vision and control parameters.")
        self._save_btn.clicked.connect(self._on_save_clicked)
        self._load_btn.clicked.connect(self._on_load_clicked)
        self._reset_btn.clicked.connect(self._on_reset_clicked)
        btn_row.addWidget(self._save_btn)
        btn_row.addWidget(self._load_btn)
        btn_row.addWidget(self._reset_btn)
        layout.addLayout(btn_row)

        self.apply_profile(initial_profile if initial_profile is not None else TunableProfile())

    def _add_slider(
        self,
        parent: QVBoxLayout,
        label_text: str,
        min_val: int,
        max_val: int,
        init_val: int,
        formatter: Callable[[int], str],
        tooltip_text: str,
    ) -> tuple[QSlider, QLabel]:
        """Create one labeled horizontal slider row with a plain-English tooltip.

        Description:
            Builds a compact caption + live readout header over a styled slider
            and attaches ``tooltip_text`` to both label and slider.

        Args:
            parent (QVBoxLayout): Target vertical layout.
            label_text (str): Parameter display name.
            min_val (int): Minimum integer tick.
            max_val (int): Maximum integer tick.
            init_val (int): Initial integer tick.
            formatter (Callable[[int], str]): Function formatting tick to display text.
            tooltip_text (str): Plain-English 1-sentence hover explanation.

        Returns:
            tuple[QSlider, QLabel]: Created slider and numeric value label.
        """
        header = QHBoxLayout()
        lbl = QLabel(label_text)
        lbl.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 10px; background: transparent;")
        lbl.setToolTip(tooltip_text)
        val_lbl = QLabel(formatter(init_val))
        val_lbl.setStyleSheet(
            f"color: {theme.ACCENT_CYAN}; font-size: 10px; font-weight: 700; background: transparent;"
        )
        header.addWidget(lbl)
        header.addStretch(1)
        header.addWidget(val_lbl)
        parent.addLayout(header)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(min_val)
        slider.setMaximum(max_val)
        slider.setValue(init_val)
        slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        slider.setToolTip(tooltip_text)

        def _on_val(val: int) -> None:
            """Update slider value readout and propagate profile change.

            Description:
                Formats current tick and triggers profile re-validation.

            Args:
                val (int): Updated slider integer value.

            Returns:
                None.
            """
            val_lbl.setText(formatter(val))
            self._on_any_control_changed()

        slider.valueChanged.connect(_on_val)
        parent.addWidget(slider)
        return (slider, val_lbl)

    def apply_master_speed(
        self,
        master_speed_pct: float,
        is_live_rc: bool = False,
    ) -> TunableProfile:
        """Proportionally scale simulator OR real-RC speed envelopes from Tab 1's Master Speed slider.

        input: master_speed_pct (float) desired speed in [20, 100]%, is_live_rc (bool) True when scaling physical RC car speeds
        output: updated validated TunableProfile emitted via profile_changed
        """
        if is_live_rc:
            r_cruise, r_straight, r_curve, r_cap = compute_real_master_scaled_speeds(
                master_speed_pct
            )
            self._real_target_cruise_speed_pct = r_cruise
            self._real_max_straight_speed_pct = r_straight
            self._real_min_curve_speed_pct = r_curve
            self._real_max_safe_corner_speed_pct = r_cap
            profile = self.build_profile()
            self.profile_changed.emit(profile)
            return profile

        cruise, max_straight, min_curve = compute_master_scaled_speeds(master_speed_pct)
        self._suppress_emit = True
        try:
            self._target_cruise_speed_pct = cruise
            self._max_spd_slider.setValue(int(round(max_straight)))
            self._min_spd_slider.setValue(int(round(min_curve)))
        finally:
            self._suppress_emit = False
        profile = self.build_profile()
        self.profile_changed.emit(profile)
        return profile

    def apply_profile(self, profile: TunableProfile) -> None:
        """Synchronize all slider handles and dropdowns to a ``TunableProfile``.

        Description:
            Updates UI controls silently without emitting duplicate intermediate
            signals, then emits one consolidated ``profile_changed`` signal.

        Args:
            profile (TunableProfile): Profile values to load into the UI.

        Returns:
            None.
        """
        self._suppress_emit = True
        try:
            self._adaptive_block_size = profile.adaptive_block_size
            self._target_cruise_speed_pct = profile.target_cruise_speed_pct
            self._stanley_heading_gain = profile.stanley_heading_gain
            self._stanley_cte_gain = profile.stanley_cte_gain
            self._pure_pursuit_gain = profile.pure_pursuit_gain
            self._throttle_min_move_rev = profile.throttle_min_move_rev
            self._sim_latency_ms = profile.sim_latency_ms
            self._enable_auto_reverse_recovery = profile.enable_auto_reverse_recovery
            self._real_car_roi_top_ratio = profile.real_car_roi_top_ratio
            self._real_wheelbase_m = profile.real_wheelbase_m
            self._real_max_straight_speed_pct = profile.real_max_straight_speed_pct
            self._real_target_cruise_speed_pct = profile.real_target_cruise_speed_pct
            self._real_min_curve_speed_pct = profile.real_min_curve_speed_pct
            self._real_max_safe_corner_speed_pct = profile.real_max_safe_corner_speed_pct
            idx = self._polarity_combo.findText(profile.polarity_mode)
            if idx >= 0:
                self._polarity_combo.setCurrentIndex(idx)
            self._roi_slider.setValue(
                int(round(profile.roi_top_ratio * settings.PERCENT_SCALE))
            )
            self._kp_slider.setValue(int(round(profile.pid_kp)))
            self._ki_slider.setValue(
                int(round(profile.pid_ki * settings.SLIDER_DECIMAL_SCALE))
            )
            self._kd_slider.setValue(
                int(round(profile.pid_kd * settings.SLIDER_DECIMAL_SCALE))
            )
            self._ff_slider.setValue(int(round(profile.curvature_ff_gain)))
            self._max_spd_slider.setValue(int(round(profile.max_straight_speed_pct)))
            self._min_spd_slider.setValue(int(round(profile.min_curve_speed_pct)))
            self._contrast_slider.setValue(int(round(profile.adaptive_c_offset)))
            self._trim_slider.setValue(int(profile.steering_trim))
            self._max_range_slider.setValue(int(profile.steering_max_range))
            self._steer_norm_left_slider.setValue(int(profile.steering_normal_left))
            self._steer_norm_right_slider.setValue(int(profile.steering_normal_right))
            self._steer_max_left_slider.setValue(int(profile.steering_max_left))
            self._steer_max_right_slider.setValue(int(profile.steering_max_right))
            self._steer_knee_slider.setValue(
                int(round(profile.steering_knee_threshold * settings.PERCENT_SCALE))
            )
            self._motor_floor_slider.setValue(int(profile.throttle_min_move_fwd))
            self._motor_cap_slider.setValue(int(profile.throttle_max_fwd))
            self._cam_offset_slider.setValue(int(round(profile.camera_center_offset_pct)))
            self._latency_slider.setValue(int(round(profile.real_car_latency_ms)))
            self._invert_steer_chk.setChecked(bool(profile.invert_steering))
        finally:
            self._suppress_emit = False
        self.profile_changed.emit(self.build_profile())

    def build_profile(self) -> TunableProfile:
        """Construct a validated ``TunableProfile`` from current slider states.

        Description:
            Keeps ``min_curve_speed_pct <= max_straight_speed_pct`` and
            preserves active ``adaptive_block_size`` and ``target_cruise_speed_pct``.

        Args:
            None.

        Returns:
            TunableProfile: Validated parameter profile matching current sliders.
        """
        max_spd = float(self._max_spd_slider.value())
        min_spd = min(max_spd, float(self._min_spd_slider.value()))
        cruise_spd = max(
            settings.MIN_TARGET_CRUISE_SPEED_PCT,
            min(settings.MAX_TARGET_CRUISE_SPEED_PCT, self._target_cruise_speed_pct),
        )
        norm_left = int(self._steer_norm_left_slider.value())
        norm_right = int(self._steer_norm_right_slider.value())
        max_left = max(norm_left, int(self._steer_max_left_slider.value()))
        max_right = max(norm_right, int(self._steer_max_right_slider.value()))
        motor_floor = int(self._motor_floor_slider.value())
        motor_cap = max(motor_floor + 1, int(self._motor_cap_slider.value()))
        return TunableProfile(
            roi_top_ratio=float(self._roi_slider.value()) / settings.PERCENT_SCALE,
            real_car_roi_top_ratio=self._real_car_roi_top_ratio,
            adaptive_block_size=self._adaptive_block_size,
            adaptive_c_offset=float(self._contrast_slider.value()),
            polarity_mode=self._polarity_combo.currentText(),
            pid_kp=float(self._kp_slider.value()),
            pid_ki=float(self._ki_slider.value()) / settings.SLIDER_DECIMAL_SCALE,
            pid_kd=float(self._kd_slider.value()) / settings.SLIDER_DECIMAL_SCALE,
            curvature_ff_gain=float(self._ff_slider.value()),
            target_cruise_speed_pct=cruise_spd,
            max_straight_speed_pct=max_spd,
            min_curve_speed_pct=min_spd,
            stanley_heading_gain=self._stanley_heading_gain,
            stanley_cte_gain=self._stanley_cte_gain,
            pure_pursuit_gain=self._pure_pursuit_gain,
            steering_trim=int(self._trim_slider.value()),
            steering_max_range=int(self._max_range_slider.value()),
            steering_normal_left=norm_left,
            steering_normal_right=norm_right,
            steering_max_left=max_left,
            steering_max_right=max_right,
            steering_knee_threshold=float(self._steer_knee_slider.value()) / settings.PERCENT_SCALE,
            throttle_min_move_fwd=motor_floor,
            throttle_max_fwd=motor_cap,
            throttle_min_move_rev=self._throttle_min_move_rev,
            camera_center_offset_pct=float(self._cam_offset_slider.value()),
            invert_steering=bool(self._invert_steer_chk.isChecked()),
            system_latency_ms=self._sim_latency_ms,
            real_car_latency_ms=float(self._latency_slider.value()),
            sim_latency_ms=self._sim_latency_ms,
            enable_auto_reverse_recovery=self._enable_auto_reverse_recovery,
            real_wheelbase_m=self._real_wheelbase_m,
            real_max_straight_speed_pct=self._real_max_straight_speed_pct,
            real_target_cruise_speed_pct=self._real_target_cruise_speed_pct,
            real_min_curve_speed_pct=self._real_min_curve_speed_pct,
            real_max_safe_corner_speed_pct=self._real_max_safe_corner_speed_pct,
        )

    def _on_any_control_changed(self) -> None:
        """Emit validated ``profile_changed`` whenever any advanced slider/combo moves.

        Description:
            Respects ``_suppress_emit`` during batch loads and keeps min/max
            speed sliders consistent.

        Args:
            None.

        Returns:
            None.
        """
        if self._suppress_emit:
            return
        if self._min_spd_slider.value() > self._max_spd_slider.value():
            self._suppress_emit = True
            self._min_spd_slider.setValue(self._max_spd_slider.value())
            self._suppress_emit = False
        self.profile_changed.emit(self.build_profile())

    def _on_save_clicked(self) -> None:
        """Persist current slider values to ``config/default_profile.json``.

        Description:
            Calls ``ProfileManager.save`` and emits a confirmation or error
            status line without crashing the UI on filesystem errors.

        Args:
            None.

        Returns:
            None.
        """
        try:
            saved_path = ProfileManager.save(
                self.build_profile(),
                settings.DEFAULT_PROFILE_PATH,
            )
            self.status_message.emit(f"Saved config profile to {saved_path.name}")
        except (OSError, ValueError) as exc:
            self.status_message.emit(f"Failed to save config profile: {exc}")

    def _on_load_clicked(self) -> None:
        """Reload tuning parameters from ``config/default_profile.json``.

        Description:
            Calls ``ProfileManager.load`` and syncs all sliders, reporting any
            malformed JSON or I/O failure cleanly via ``status_message``.

        Args:
            None.

        Returns:
            None.
        """
        try:
            loaded = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)
        except (OSError, ValueError) as exc:
            self.status_message.emit(f"Failed to load config profile: {exc}")
            return
        self.apply_profile(loaded)
        self.status_message.emit("Loaded saved config profile")

    def _on_reset_clicked(self) -> None:
        """Reset all sliders to canonical ``settings`` factory defaults.

        Description:
            Restores baseline calibrated tuning immediately.

        Args:
            None.

        Returns:
            None.
        """
        self.apply_profile(TunableProfile())
        self.status_message.emit("Restored factory default tuning profile")
