"""Live parameter tuning sidebar widget with Save/Load JSON profile persistence.

Description:
    Exposes real-time sliders for ROI Horizon %, PID gains (Kp, Ki, Kd, FF),
    Max Straight Speed %, Min Curve Speed %, Adaptive Contrast Offset, and
    Polarity Mode Override, emitting a validated ``TunableProfile`` whenever
    any control changes.
"""

from typing import Callable, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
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


class TuningPanel(QFrame):
    """Interactive parameter tuning card with live profile emission and persistence.

    Description:
        Allows operators to calibrate vision and PID parameters live while
        driving in Simulation, replaying Video Files, or running Live RC Car,
        and persist tuned settings to ``config/default_profile.json``.
    """

    profile_changed = pyqtSignal(object)
    status_message = pyqtSignal(str)

    def __init__(self, initial_profile: Optional[TunableProfile] = None) -> None:
        """Construct live sliders, polarity dropdown, and Save/Load/Reset buttons.

        Description:
            Initializes every slider strictly from ``settings`` bounds and
            syncs visual handles to ``initial_profile``.

        Args:
            initial_profile (Optional[TunableProfile]): Starting parameter profile.

        Returns:
            None.
        """
        super().__init__()
        self.setObjectName("Card")
        self._suppress_emit: bool = False
        self._adaptive_block_size: int = settings.DEFAULT_ADAPTIVE_BLOCK_SIZE

        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
        )
        layout.setSpacing(theme.CARD_SPACING_TIGHT_PX)

        title = QLabel("LIVE TUNING & CALIBRATION")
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
        for mode in settings.VALID_POLARITY_MODES:
            self._polarity_combo.addItem(mode)
        self._polarity_combo.currentTextChanged.connect(self._on_any_control_changed)
        pol_row.addWidget(pol_lbl)
        pol_row.addWidget(self._polarity_combo, stretch=1)
        layout.addLayout(pol_row)

        # Scaled integer sliders (mapped deterministically to float parameters)
        dec_scale = settings.SLIDER_DECIMAL_SCALE
        self._cruise_spd_slider, self._cruise_spd_lbl = self._add_slider(
            layout,
            "Target Cruise Speed",
            settings.SLIDER_CRUISE_SPD_MIN,
            settings.SLIDER_CRUISE_SPD_MAX,
            settings.SLIDER_CRUISE_SPD_DEFAULT,
            lambda v: f"{v}%",
        )
        self._cruise_spd_lbl.setStyleSheet(
            f"color: {theme.ACCENT_YELLOW}; font-size: 12px; font-weight: 800; background: transparent;"
        )
        self._roi_slider, self._roi_lbl = self._add_slider(
            layout,
            "ROI Horizon",
            settings.SLIDER_ROI_MIN_PCT,
            settings.SLIDER_ROI_MAX_PCT,
            settings.SLIDER_ROI_DEFAULT_PCT,
            lambda v: f"{v}%",
        )
        self._kp_slider, self._kp_lbl = self._add_slider(
            layout,
            "PID Kp",
            settings.SLIDER_KP_MIN,
            settings.SLIDER_KP_MAX,
            settings.SLIDER_KP_DEFAULT,
            lambda v: f"{v:.1f}",
        )
        self._ki_slider, self._ki_lbl = self._add_slider(
            layout,
            "PID Ki",
            settings.SLIDER_KI_MIN_TENTHS,
            settings.SLIDER_KI_MAX_TENTHS,
            settings.SLIDER_KI_DEFAULT_TENTHS,
            lambda v: f"{v / dec_scale:.1f}",
        )
        self._kd_slider, self._kd_lbl = self._add_slider(
            layout,
            "PID Kd",
            settings.SLIDER_KD_MIN_TENTHS,
            settings.SLIDER_KD_MAX_TENTHS,
            settings.SLIDER_KD_DEFAULT_TENTHS,
            lambda v: f"{v / dec_scale:.1f}",
        )
        self._ff_slider, self._ff_lbl = self._add_slider(
            layout,
            "Curve FF",
            settings.SLIDER_FF_MIN,
            settings.SLIDER_FF_MAX,
            settings.SLIDER_FF_DEFAULT,
            lambda v: f"{v:.1f}",
        )
        self._max_spd_slider, self._max_spd_lbl = self._add_slider(
            layout,
            "Max Straight Spd",
            settings.SLIDER_MAX_SPD_MIN,
            settings.SLIDER_MAX_SPD_MAX,
            settings.SLIDER_MAX_SPD_DEFAULT,
            lambda v: f"{v}%",
        )
        self._min_spd_slider, self._min_spd_lbl = self._add_slider(
            layout,
            "Min Curve Spd",
            settings.SLIDER_MIN_SPD_MIN,
            settings.SLIDER_MIN_SPD_MAX,
            settings.SLIDER_MIN_SPD_DEFAULT,
            lambda v: f"{v}%",
        )
        self._contrast_slider, self._contrast_lbl = self._add_slider(
            layout,
            "Contrast Offset",
            settings.SLIDER_CONTRAST_MIN,
            settings.SLIDER_CONTRAST_MAX,
            settings.SLIDER_CONTRAST_DEFAULT,
            lambda v: f"{v:.1f}",
        )

        # Save / Load / Reset buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(theme.CARD_SPACING_TIGHT_PX)
        self._save_btn = QPushButton("Save Config")
        self._load_btn = QPushButton("Load Config")
        self._reset_btn = QPushButton("Defaults")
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
    ) -> tuple[QSlider, QLabel]:
        """Create one labeled horizontal slider row and connect change signals.

        Description:
            Builds a compact caption + live readout header over a styled slider.

        Args:
            parent (QVBoxLayout): Target vertical layout.
            label_text (str): Parameter display name.
            min_val (int): Minimum integer tick.
            max_val (int): Maximum integer tick.
            init_val (int): Initial integer tick.
            formatter (Callable[[int], str]): Function formatting tick to display text.

        Returns:
            tuple[QSlider, QLabel]: Created slider and numeric value label.
        """
        header = QHBoxLayout()
        lbl = QLabel(label_text)
        lbl.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 11px; background: transparent;")
        val_lbl = QLabel(formatter(init_val))
        val_lbl.setStyleSheet(
            f"color: {theme.ACCENT_CYAN}; font-size: 11px; font-weight: 700; background: transparent;"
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
            idx = self._polarity_combo.findText(profile.polarity_mode)
            if idx >= 0:
                self._polarity_combo.setCurrentIndex(idx)
            self._cruise_spd_slider.setValue(int(round(profile.target_cruise_speed_pct)))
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
        finally:
            self._suppress_emit = False
        self.profile_changed.emit(self.build_profile())

    def build_profile(self) -> TunableProfile:
        """Construct a validated ``TunableProfile`` from current slider states.

        Description:
            Automatically keeps ``min_curve_speed_pct <= max_straight_speed_pct``
            and preserves the active ``adaptive_block_size`` so slider drags
            never raise a validation error or drop loaded config fields.

        Args:
            None.

        Returns:
            TunableProfile: Validated parameter profile matching current sliders.
        """
        cruise_spd = float(self._cruise_spd_slider.value())
        max_spd = max(cruise_spd, float(self._max_spd_slider.value()))
        min_spd = min(max_spd, float(self._min_spd_slider.value()))
        return TunableProfile(
            roi_top_ratio=float(self._roi_slider.value()) / settings.PERCENT_SCALE,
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
        )

    def _on_any_control_changed(self) -> None:
        """Emit validated ``profile_changed`` whenever any slider/combo moves.

        Description:
            Respects ``_suppress_emit`` during batch loads and keeps min curve,
            target cruise, and max straight speed sliders consistent.

        Args:
            None.

        Returns:
            None.
        """
        if self._suppress_emit:
            return
        if self._cruise_spd_slider.value() > self._max_spd_slider.value():
            self._suppress_emit = True
            self._max_spd_slider.setValue(self._cruise_spd_slider.value())
            self._suppress_emit = False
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
