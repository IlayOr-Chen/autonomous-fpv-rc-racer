"""Main Tesla-style Autopilot Mission Control window orchestrating all subsystems.

Description:
    Connects the three input sources (Interactive Multi-Theme FPV Simulator,
    Recorded FPV Videos in ``data/``, and Live WiFi RC Car RTSP/UDP) through
    the exact same ``ColorAgnosticVisionPipeline``, ``AutopilotController``,
    ``TeslaOverlayRenderer``, and ``RaceRecorder`` inside a responsive dark
    PyQt6 dashboard with global WASD/Arrow + Emergency Stop hotkeys.
"""

from pathlib import Path
import time
from typing import Optional

import numpy as np
from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtGui import QCloseEvent, QFocusEvent, QImage, QKeyEvent, QPixmap, QResizeEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.config import ProfileManager, TunableProfile, settings
from src.control import (
    AutonomousEngineLoop,
    AutopilotController,
    ControlCommand,
    ManualInputState,
)
from src.gui import theme
from src.gui.widgets import (
    MasterSpeedPanel,
    MiniMapWidget,
    SteeringWheelGaugeWidget,
    TelemetryPanel,
    TuningPanel,
)
from src.hardware import (
    IsolatedStreamGrabber,
    RCCarDriver,
    VideoFilePlayer,
)
from src.recorder import RaceRecorder
from src.simulation import FPVSimulatorRenderer, SimCarInterface, SimulationSnapshot
from src.vision import ColorAgnosticVisionPipeline, TeslaOverlayRenderer, VisionResult


class MissionControlWindow(QMainWindow):
    """Primary PyQt6 Mission Control Dashboard for Autonomous FPV RC Racing.

    Description:
        Runs a non-blocking periodic Qt tick loop driving live FPV vision,
        AR HUD rendering, animated steering wheel/speedometer gauges, 2D
        mini-map updates, manual/autonomous control arbitration, live tuning
        sliders, and synchronized race recording.

    Args:
        data_dir (Path): Directory scanned for local FPV video files.
        recordings_dir (Path): Directory where recordings and screenshots save.
        auto_start_timer (bool): Start the 30 FPS refresh timer immediately
            (can be disabled in headless unit tests for deterministic stepping).
    """

    def __init__(
        self,
        data_dir: Path = settings.DATA_DIR,
        recordings_dir: Path = settings.RECORDINGS_DIR,
        auto_start_timer: bool = True,
    ) -> None:
        """Initialize all subsystems, build dashboard layout, and install hotkeys.

        Description:
            Loads the saved ``TunableProfile``, initializes vision, autopilot,
            simulator, recorder, and dark Tesla UI layout, and opens the
            default Simulation source.

        Args:
            data_dir (Path): Directory containing local ``data/*.mp4`` clips.
            recordings_dir (Path): Output directory for ``RaceRecorder``.
            auto_start_timer (bool): Whether to start the QTimer automatically.

        Returns:
            None.
        """
        super().__init__()
        self._data_dir: Path = Path(data_dir)
        self._recordings_dir: Path = Path(recordings_dir)
        self._profile: TunableProfile = ProfileManager.load(settings.DEFAULT_PROFILE_PATH)

        # Core autonomous driving subsystems
        self._vision: ColorAgnosticVisionPipeline = ColorAgnosticVisionPipeline(self._profile)
        self._autopilot: AutopilotController = AutopilotController(
            profile=self._profile,
            initial_mode=settings.MODE_AUTONOMOUS,
        )
        self._renderer: TeslaOverlayRenderer = TeslaOverlayRenderer()
        self._recorder: RaceRecorder = RaceRecorder(output_dir=self._recordings_dir)

        # Backends (active based on selected source)
        self._sim: SimCarInterface = SimCarInterface(theme_name=settings.SIM_THEME_F1_GRAND_PRIX)
        self._sim.connect()
        self._video_player: Optional[VideoFilePlayer] = None
        self._live_grabber: Optional[IsolatedStreamGrabber] = None
        self._driving_engine: Optional[AutonomousEngineLoop] = None
        self._rc_driver: Optional[RCCarDriver] = None

        # Runtime loop & UI state
        self._active_source: str = settings.SOURCE_SIMULATION
        self._sim_paused: bool = False
        self._tick_in_progress: bool = False
        self._timer_running: bool = False
        self._manual_keys: ManualInputState = ManualInputState()
        self._last_tick_mono: float = time.monotonic()
        self._last_ui_paint_mono: float = 0.0
        self._smoothed_fps: float = settings.DEFAULT_VIDEO_FPS
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_overlay_frame: Optional[np.ndarray] = None
        self._last_source_fps: float = settings.DEFAULT_VIDEO_FPS
        self._last_live_frame_id: int = 0
        self._last_rendered_frame_id: int = 0
        self._last_live_frame_mono: float = time.monotonic()
        self._live_watchdog_tripped: bool = False
        self._last_command: ControlCommand = ControlCommand(
            wheel_pct=settings.WHEEL_PERCENT_CENTER,
            speed_pct=settings.SPEED_PERCENT_MIN,
            mode=settings.MODE_AUTONOMOUS,
        )
        self._last_sim_snapshot: SimulationSnapshot = self._sim.reset()

        self._build_ui()
        self._refresh_video_list()
        self._update_source_controls_visibility()
        self._update_mode_button_style()
        self._render_current_sim_frame(step_sim=False)

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        self._timer: QTimer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.tick)
        if auto_start_timer:
            self._timer_running = True
            self._timer.start(settings.GUI_REFRESH_INTERVAL_MS)

    @property
    def active_source(self) -> str:
        """Return currently selected video/control source name.

        Description:
            Exposed for telemetry inspection and automated GUI tests.

        Args:
            None.

        Returns:
            str: Active source identifier from ``settings.AVAILABLE_SOURCES``.
        """
        return self._active_source

    @property
    def autopilot(self) -> AutopilotController:
        """Return the active ``AutopilotController`` instance.

        Description:
            Allows tests and diagnostics to inspect mode and emergency stop state.

        Args:
            None.

        Returns:
            AutopilotController: Active control arbiter.
        """
        return self._autopilot

    @property
    def recorder(self) -> RaceRecorder:
        """Return the active ``RaceRecorder`` instance.

        Description:
            Allows tests to verify synchronized recording session outputs.

        Args:
            None.

        Returns:
            RaceRecorder: Synchronized MP4/CSV recorder.
        """
        return self._recorder

    def _build_ui(self) -> None:
        """Assemble the Tesla-style Mission Control window layout and controls.

        Description:
            Constructs the main FPV AR viewport, source & playback bar, mode
            and Emergency Stop bar, and scrollable right-hand telemetry sidebar.

        Args:
            None.

        Returns:
            None.
        """
        self.setWindowTitle(settings.GUI_WINDOW_TITLE)
        self.setMinimumSize(
            settings.GUI_MIN_WINDOW_WIDTH,
            settings.GUI_MIN_WINDOW_HEIGHT,
        )
        self.resize(
            settings.GUI_DEFAULT_WINDOW_WIDTH,
            settings.GUI_DEFAULT_WINDOW_HEIGHT,
        )
        self.setStyleSheet(theme.build_mission_control_stylesheet())

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(
            theme.WINDOW_MARGIN_PX,
            theme.WINDOW_MARGIN_PX,
            theme.WINDOW_MARGIN_PX,
            theme.WINDOW_MARGIN_PX,
        )
        main_layout.setSpacing(theme.WINDOW_SPACING_PX)

        # ======================================================================
        # LEFT PRIMARY VIEWPORT & CONTROL DECK (~72% WIDTH)
        # ======================================================================
        left_col = QVBoxLayout()
        left_col.setSpacing(theme.LEFT_COL_SPACING_PX)

        # Top Source & Theme / Video / RTSP Bar (compact fixed height)
        source_card = QFrame()
        source_card.setObjectName("Card")
        source_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        source_layout = QHBoxLayout(source_card)
        source_layout.setContentsMargins(
            theme.BAR_MARGIN_H_PX,
            theme.BAR_MARGIN_V_PX,
            theme.BAR_MARGIN_H_PX,
            theme.BAR_MARGIN_V_PX,
        )
        source_layout.setSpacing(theme.BAR_SPACING_PX)

        src_lbl = QLabel("SOURCE:")
        src_lbl.setObjectName("SectionTitle")
        self._source_combo = QComboBox()
        for src_name in settings.AVAILABLE_SOURCES:
            self._source_combo.addItem(src_name)
        self._source_combo.currentTextChanged.connect(self.switch_source)

        self._theme_combo = QComboBox()
        for theme_name in settings.SIM_GUI_THEMES:
            self._theme_combo.addItem(theme_name)
        self._theme_combo.currentTextChanged.connect(self.switch_sim_theme)

        self._video_combo = QComboBox()
        self._video_combo.currentTextChanged.connect(self._on_video_selected)

        self._rtsp_input = QLineEdit(settings.DEFAULT_RTSP_URL)
        self._rtsp_input.setPlaceholderText(settings.DEFAULT_RTSP_URL)
        self._connect_live_btn = QPushButton("Reconnect")
        self._connect_live_btn.clicked.connect(self._reconnect_live_rc)

        self._horizon_chk = QCheckBox("Horizon")
        self._horizon_chk.setChecked(True)
        self._horizon_chk.setToolTip("Show or hide the ROI horizon crop line on the FPV feed.")
        self._debug_chk = QCheckBox("CV Mask")
        self._debug_chk.setChecked(True)
        self._debug_chk.setToolTip("Show or hide the Picture-in-Picture computer vision mask.")

        source_layout.addWidget(src_lbl)
        source_layout.addWidget(self._source_combo)
        source_layout.addWidget(self._theme_combo)
        source_layout.addWidget(self._video_combo)
        source_layout.addWidget(self._rtsp_input, stretch=1)
        source_layout.addWidget(self._connect_live_btn)
        source_layout.addStretch(1)
        source_layout.addWidget(self._horizon_chk)
        source_layout.addWidget(self._debug_chk)
        left_col.addWidget(source_card, stretch=0)

        # Live FPV AR Video Display (expands to fill all remaining center space cleanly)
        video_frame = QFrame()
        video_frame.setObjectName("Card")
        video_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        video_box = QVBoxLayout(video_frame)
        video_box.setContentsMargins(
            theme.VIDEO_FRAME_MARGIN_PX,
            theme.VIDEO_FRAME_MARGIN_PX,
            theme.VIDEO_FRAME_MARGIN_PX,
            theme.VIDEO_FRAME_MARGIN_PX,
        )
        self._video_label = QLabel("Initializing FPV Feed...")
        self._video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_label.setMinimumSize(
            settings.GUI_VIDEO_MIN_WIDTH,
            settings.GUI_VIDEO_MIN_HEIGHT,
        )
        self._video_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Ignored,
        )
        self._video_label.setStyleSheet(
            f"background-color: {theme.BG_VIEWPORT}; border-radius: 6px;"
        )
        video_box.addWidget(self._video_label, stretch=1)
        left_col.addWidget(video_frame, stretch=1)

        # Playback, Driving Mode, Recording & Emergency Stop Deck (ALWAYS 100% visible)
        action_card = QFrame()
        action_card.setObjectName("Card")
        action_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        action_vbox = QVBoxLayout(action_card)
        action_vbox.setContentsMargins(
            theme.BAR_MARGIN_H_PX,
            theme.BAR_MARGIN_V_PX,
            theme.BAR_MARGIN_H_PX,
            theme.BAR_MARGIN_V_PX,
        )
        action_vbox.setSpacing(theme.BAR_SPACING_PX)

        row1 = QHBoxLayout()
        row1.setSpacing(theme.BAR_SPACING_PX)
        self._mode_btn = QPushButton("MODE: AUTONOMOUS (M)")
        self._mode_btn.clicked.connect(self.toggle_driving_mode)
        self._play_pause_btn = QPushButton("Pause")
        self._play_pause_btn.clicked.connect(self.toggle_play_pause)
        self._step_btn = QPushButton("Step")
        self._step_btn.clicked.connect(self.step_single_frame)
        self._loop_chk = QCheckBox("Loop")
        self._loop_chk.setChecked(True)
        self._loop_chk.toggled.connect(self._on_loop_toggled)
        self._replay_btn = QPushButton("Reset")
        self._replay_btn.clicked.connect(self.replay_or_reset)
        self._recovery_chk = QCheckBox("Auto-Recovery Reverse")
        self._recovery_chk.setChecked(True)
        self._recovery_chk.setToolTip(
            "Automatically reverse and counter-steer back onto the lane if the car drifts off-track."
        )
        self._recovery_chk.toggled.connect(self._on_recovery_toggled)

        row1.addWidget(self._mode_btn)
        row1.addWidget(self._play_pause_btn)
        row1.addWidget(self._step_btn)
        row1.addWidget(self._replay_btn)
        row1.addWidget(self._loop_chk)
        row1.addWidget(self._recovery_chk)
        row1.addStretch(1)
        action_vbox.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(theme.BAR_SPACING_PX)
        self._record_btn = QPushButton("RECORD RACE (Raw + Overlay + CSV)")
        self._record_btn.clicked.connect(self.toggle_recording)
        self._screenshot_btn = QPushButton("Screenshot")
        self._screenshot_btn.clicked.connect(self.capture_screenshot)
        self._estop_btn = QPushButton("EMERGENCY STOP  [SPACE / ESC]")
        self._estop_btn.setObjectName("EmergencyStopButton")
        self._estop_btn.clicked.connect(self.trigger_emergency_stop)

        row2.addWidget(self._record_btn)
        row2.addWidget(self._screenshot_btn)
        row2.addWidget(self._estop_btn, stretch=1)
        action_vbox.addLayout(row2)

        self._status_bar_lbl = QLabel(
            "Keys: W/A/S/D or Arrows (Manual) | M (Auto/Manual) | SPACE / ESC (Emergency Stop)"
        )
        self._status_bar_lbl.setStyleSheet(
            f"color: {theme.TEXT_MUTED}; font-size: 10px; background: transparent;"
        )
        action_vbox.addWidget(self._status_bar_lbl)
        left_col.addWidget(action_card, stretch=0)

        main_layout.addLayout(left_col, stretch=settings.GUI_LEFT_DECK_STRETCH)

        # ======================================================================
        # RIGHT 2-TAB SIDEBAR (~28% WIDTH — CLEAN KISS CONTROL + ADVANCED TUNING)
        # ======================================================================
        self._sidebar_tabs = QTabWidget()
        self._sidebar_tabs.setMinimumWidth(settings.GUI_SIDEBAR_MIN_WIDTH)
        self._sidebar_tabs.setMaximumWidth(settings.GUI_SIDEBAR_MAX_WIDTH)

        # --- TAB 1: Control (Default — Zero Scrollbars, Always Fully Visible) ---
        control_tab = QWidget()
        control_layout = QVBoxLayout(control_tab)
        control_layout.setContentsMargins(
            theme.BAR_SPACING_PX,
            theme.BAR_SPACING_PX,
            theme.BAR_SPACING_PX,
            theme.BAR_SPACING_PX,
        )
        control_layout.setSpacing(theme.SIDEBAR_SPACING_PX)

        self._minimap_widget = MiniMapWidget()
        self._telemetry_panel = TelemetryPanel()
        self._gauge_widget = SteeringWheelGaugeWidget()
        self._master_speed_panel = MasterSpeedPanel(
            initial_speed_pct=self._profile.target_cruise_speed_pct
        )
        self._master_speed_panel.master_speed_changed.connect(self._on_master_speed_changed)

        control_layout.addWidget(self._minimap_widget)
        control_layout.addWidget(self._telemetry_panel)
        control_layout.addWidget(self._gauge_widget)
        control_layout.addWidget(self._master_speed_panel)
        control_layout.addStretch(1)

        # --- TAB 2: Advanced Tuning (Engineers / Calibration with Tooltips) ---
        tuning_scroll = QScrollArea()
        tuning_scroll.setWidgetResizable(True)
        tuning_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        tuning_container = QWidget()
        tuning_layout = QVBoxLayout(tuning_container)
        tuning_layout.setContentsMargins(
            theme.BAR_SPACING_PX,
            theme.BAR_SPACING_PX,
            theme.BAR_SPACING_PX,
            theme.BAR_SPACING_PX,
        )
        tuning_layout.setSpacing(theme.SIDEBAR_SPACING_PX)

        self._tuning_panel = TuningPanel(initial_profile=self._profile)
        self._tuning_panel.profile_changed.connect(self._on_profile_changed)
        self._tuning_panel.status_message.connect(self._set_status)
        tuning_layout.addWidget(self._tuning_panel)
        tuning_layout.addStretch(1)
        tuning_scroll.setWidget(tuning_container)

        self._sidebar_tabs.addTab(control_tab, "Control")
        self._sidebar_tabs.addTab(tuning_scroll, "Advanced Tuning")
        main_layout.addWidget(self._sidebar_tabs, stretch=settings.GUI_SIDEBAR_STRETCH)

    # ==========================================================================
    # SOURCE & PLAYBACK ORCHESTRATION
    # ==========================================================================

    def switch_source(self, source_name: str) -> None:
        """Switch cleanly between Simulation, Video File (data/), and Live RC Car.

        Description:
            Stops active recording or hardware threads safely before activating
            the newly selected source, and resets vision/PID temporal state.

        Args:
            source_name (str): Target source from ``settings.AVAILABLE_SOURCES``.

        Returns:
            None.
        """
        if source_name == self._active_source:
            return

        if self._recorder.is_recording:
            self.toggle_recording()

        self._teardown_non_sim_sources()
        self._active_source = source_name
        self._vision.reset()
        self._autopilot.reset()
        self._sim_paused = False
        self._play_pause_btn.setText("Pause")

        if source_name == settings.SOURCE_SIMULATION:
            self._last_sim_snapshot = self._sim.reset()
            self._last_source_fps = settings.DEFAULT_VIDEO_FPS
            self._recovery_chk.setChecked(True)
            self._autopilot.set_auto_recovery_enabled(True)
            self._autopilot.configure_source_latency(is_live_rc=False)
            self._vision.configure_source_roi(is_live_rc=False)
            self._autopilot.set_mode(settings.MODE_AUTONOMOUS)
            self._master_speed_panel.set_master_speed(
                int(round(self._profile.target_cruise_speed_pct)),
                emit=False,
            )
            self._manual_keys.speed_override_pct = float(self._master_speed_panel.speed_value)
            self._render_current_sim_frame(step_sim=False)
            self._set_status(f"Switched to Simulation ({self._sim.theme.name})")

        elif source_name == settings.SOURCE_VIDEO_FILE:
            self._minimap_widget.set_standby("Mini-Map active in Simulation Mode")
            self._recovery_chk.setChecked(False)
            self._autopilot.set_auto_recovery_enabled(False)
            self._autopilot.configure_source_latency(is_live_rc=False)
            self._vision.configure_source_roi(is_live_rc=False)
            self._master_speed_panel.set_master_speed(
                int(round(self._profile.target_cruise_speed_pct)),
                emit=False,
            )
            self._manual_keys.speed_override_pct = float(self._master_speed_panel.speed_value)
            self._refresh_video_list()
            self._open_selected_video()

        elif source_name == settings.SOURCE_LIVE_RC_CAR:
            self._minimap_widget.set_standby("Live FPV Telemetry Active (SharedMemory RTSP + Engine)")
            # Safety-first: start live hardware in MANUAL at recommended real-car speed (user can boost via slider)
            self._recovery_chk.setChecked(self._profile.enable_auto_reverse_recovery)
            self._autopilot.set_auto_recovery_enabled(self._profile.enable_auto_reverse_recovery)
            self._autopilot.configure_source_latency(is_live_rc=True)
            self._vision.configure_source_roi(is_live_rc=True)
            self._master_speed_panel.set_master_speed(
                int(round(self._profile.real_target_cruise_speed_pct)),
                emit=False,
            )
            self._manual_keys.speed_override_pct = float(self._master_speed_panel.speed_value)
            self._autopilot.set_mode(settings.MODE_MANUAL)
            self._reconnect_live_rc()

        self._update_source_controls_visibility()
        self._update_mode_button_style()

    def switch_sim_theme(self, theme_name: str) -> None:
        """Switch the simulator track visual theme dynamically and sync Mini-RC real-scale profile when active.

        input: theme_name (str) theme identifier from settings.SIM_GUI_THEMES
        output: None
        """
        self._sim.set_theme(theme_name)
        is_real_mini = self._sim.real_mini_rc_mode
        if self._active_source == settings.SOURCE_SIMULATION:
            self._vision.configure_source_roi(is_live_rc=is_real_mini)
            self._autopilot.configure_source_latency(is_live_rc=is_real_mini)
            self._autopilot.reset()
        self._vision.reset()
        if self._active_source == settings.SOURCE_SIMULATION:
            self._last_sim_snapshot = self._sim.render_snapshot()
            self._render_current_sim_frame(step_sim=False)
        self._set_status(f"Simulator track theme set to: {theme_name}")

    def toggle_driving_mode(self) -> None:
        """Toggle between AUTONOMOUS and MANUAL control modes.

        Description:
            Updates button color, telemetry badge, and status notification.

        Args:
            None.

        Returns:
            None.
        """
        new_mode = self._autopilot.toggle_auto_manual()
        self._update_mode_button_style()
        self._set_status(f"Control mode switched to {new_mode}")

    def trigger_emergency_stop(self) -> None:
        """Execute immediate Emergency Stop across controller and active car backend.

        Description:
            Latches ``STOPPED`` mode, zeroes steering/throttle gauges, halts
            the simulator car, and transmits 10x stop+center UDP packets when
            connected to the real RC car.

        Args:
            None.

        Returns:
            None.
        """
        self._autopilot.trigger_emergency_stop()
        if self._active_source == settings.SOURCE_SIMULATION:
            self._sim.emergency_stop()
        if self._rc_driver is not None and self._rc_driver.is_connected:
            self._rc_driver.emergency_stop()

        self._gauge_widget.update_controls(
            settings.WHEEL_PERCENT_CENTER,
            settings.SPEED_PERCENT_MIN,
        )
        self._update_mode_button_style()
        self._set_status("EMERGENCY STOP ENGAGED — Press 'MODE' to resume in MANUAL")

    def toggle_play_pause(self) -> None:
        """Toggle Play/Pause for Simulation or Video File playback.

        Description:
            Pauses or resumes frame progression cleanly without freezing UI.

        Args:
            None.

        Returns:
            None.
        """
        if self._active_source == settings.SOURCE_SIMULATION:
            self._sim_paused = not self._sim_paused
            self._play_pause_btn.setText("Play" if self._sim_paused else "Pause")
            self._set_status("Simulation paused" if self._sim_paused else "Simulation running")
        elif self._active_source == settings.SOURCE_VIDEO_FILE and self._video_player is not None:
            paused = self._video_player.toggle_pause()
            self._play_pause_btn.setText("Play" if paused else "Pause")
            self._set_status("Video paused" if paused else "Video playing")

    def step_single_frame(self) -> None:
        """Advance exactly one frame while paused in Simulation or Video File mode.

        Description:
            Enables frame-by-frame inspection of lane tracking and control outputs.

        Args:
            None.

        Returns:
            None.
        """
        if self._active_source == settings.SOURCE_SIMULATION:
            self._sim_paused = True
            self._play_pause_btn.setText("Play")
            self._render_current_sim_frame(step_sim=True)
        elif self._active_source == settings.SOURCE_VIDEO_FILE and self._video_player is not None:
            self._play_pause_btn.setText("Play")
            pkt = self._video_player.step_frame()
            if pkt is not None:
                self._process_external_frame(
                    pkt.frame,
                    dt=1.0 / max(1.0, pkt.source_fps),
                    force_paint=True,
                )

    def replay_or_reset(self) -> None:
        """Reset Simulation race to start line or replay active Video File from frame 0.

        Description:
            Clears vision/PID state and restarts the active run cleanly.

        Args:
            None.

        Returns:
            None.
        """
        self._vision.reset()
        self._autopilot.reset()
        if self._active_source == settings.SOURCE_SIMULATION:
            self._last_sim_snapshot = self._sim.reset()
            self._sim_paused = False
            self._play_pause_btn.setText("Pause")
            self._render_current_sim_frame(step_sim=False)
            self._set_status("Simulation race reset to start/finish line")
        elif self._active_source == settings.SOURCE_VIDEO_FILE and self._video_player is not None:
            self._video_player.replay()
            self._play_pause_btn.setText("Pause")
            self._set_status("Video replaying from frame 0")

    def toggle_recording(self) -> None:
        """Start or stop synchronized recording (raw MP4, overlay MP4, CSV).

        Description:
            Opens ``RaceRecorder`` matching the active frame resolution and
            source FPS, or finalizes files and displays the output path.

        Args:
            None.

        Returns:
            None.
        """
        if self._recorder.is_recording:
            paths = self._recorder.stop()
            self._record_btn.setObjectName("")
            self._record_btn.setText("RECORD RACE (Raw + Overlay + CSV)")
            self._record_btn.setStyleSheet("")
            self._telemetry_panel.update_badges(self._autopilot.mode, is_recording=False)
            if paths is not None:
                self._set_status(
                    f"Saved recording: {paths.raw_video_path.name}, "
                    f"{paths.overlay_video_path.name}, {paths.telemetry_csv_path.name}"
                )
            return

        if self._last_raw_frame is None:
            self._set_status("Cannot start recording before first frame arrives")
            return

        h, w = self._last_raw_frame.shape[:2]
        try:
            paths = self._recorder.start(
                frame_width=w,
                frame_height=h,
                fps=self._last_source_fps,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self._set_status(f"Unable to start recording: {exc}")
            return

        self._record_btn.setObjectName("RecordActiveButton")
        self._record_btn.setText("STOP RECORDING")
        self._record_btn.setStyleSheet(
            f"background-color: {theme.BG_MODE_STOP}; "
            f"border: 1px solid {theme.ACCENT_RED}; color: {theme.TEXT_MODE_STOP};"
        )
        self._telemetry_panel.update_badges(self._autopilot.mode, is_recording=True)
        self._set_status(f"Recording race -> {paths.telemetry_csv_path.name}")

    def capture_screenshot(self) -> Optional[Path]:
        """Save the current annotated AR overlay frame as a PNG screenshot.

        Description:
            Writes a timestamped PNG into ``recordings/`` via ``RaceRecorder``.

        Args:
            None.

        Returns:
            Optional[Path]: Saved PNG path, or None if no frame is available yet.
        """
        target = self._last_overlay_frame if self._last_overlay_frame is not None else self._last_raw_frame
        if target is None:
            self._set_status("No frame available to capture")
            return None
        try:
            path = self._recorder.save_screenshot(target)
        except (OSError, RuntimeError) as exc:
            self._set_status(f"Screenshot failed: {exc}")
            return None
        self._set_status(f"Screenshot saved: {path.name}")
        return path

    # ==========================================================================
    # MAIN REAL-TIME TICK LOOP
    # ==========================================================================

    def tick(self) -> None:
        """Execute one non-reentrant real-time tick and reschedule with guaranteed event-loop yield.

        input: none
        output: None
        """
        if self._tick_in_progress:
            return
        self._tick_in_progress = True
        tick_start = time.monotonic()
        try:
            wall_dt = max(
                settings.GUI_TICK_MIN_DT_SEC,
                min(settings.GUI_TICK_MAX_DT_SEC, tick_start - self._last_tick_mono),
            )
            self._last_tick_mono = tick_start
            inst_fps = 1.0 / wall_dt
            fps_alpha = settings.GUI_FPS_SMOOTH_ALPHA
            self._smoothed_fps = (
                (1.0 - fps_alpha) * self._smoothed_fps + fps_alpha * inst_fps
            )

            if self._active_source == settings.SOURCE_SIMULATION:
                self._render_current_sim_frame(step_sim=not self._sim_paused)
            elif self._active_source == settings.SOURCE_VIDEO_FILE:
                if self._video_player is not None and self._video_player.is_opened:
                    if not self._video_player.is_paused:
                        pkt = self._video_player.next_frame()
                        if pkt is not None:
                            self._last_source_fps = pkt.source_fps
                            self._process_external_frame(
                                pkt.frame,
                                dt=1.0 / max(1.0, pkt.source_fps),
                            )
                        else:
                            self._video_player.pause()
                            self._play_pause_btn.setText("Play")
                            self._set_status(
                                "Video playback finished — click Replay or enable Loop"
                            )
            elif self._active_source == settings.SOURCE_LIVE_RC_CAR:
                self._tick_live_rc_source(now=tick_start, wall_dt=wall_dt)
        finally:
            self._tick_in_progress = False
            if self._timer_running:
                elapsed_ms = (time.monotonic() - tick_start) * settings.MS_PER_SECOND
                target_interval_ms = (
                    settings.GUI_LIVE_POLL_INTERVAL_MS
                    if self._active_source == settings.SOURCE_LIVE_RC_CAR
                    else settings.GUI_REFRESH_INTERVAL_MS
                )
                next_delay = max(
                    settings.GUI_TIMER_MIN_IDLE_MS,
                    int(round(float(target_interval_ms) - elapsed_ms)),
                )
                self._timer.start(next_delay)

    def _tick_live_rc_source(self, now: float, wall_dt: float) -> None:
        """Read latest decoupled driving-engine snapshot for lightweight GUI repaint & watchdog safety.

        input: now (float) monotonic timestamp in seconds, wall_dt (float) elapsed tick duration
        output: None
        """
        if self._driving_engine is not None:
            self._driving_engine.set_overlay_flags(
                show_horizon=self._horizon_chk.isChecked(),
                show_debug_mask=self._debug_chk.isChecked(),
            )
            self._driving_engine.set_manual_input(self._manual_keys)
            snap = self._driving_engine.get_latest_snapshot()
            if snap is not None and snap.frame_id == self._last_rendered_frame_id:
                # No new frame since last repaint: skip UI work cleanly on the fast 10 ms poll
                if self._autopilot.mode == settings.MODE_MANUAL:
                    cmd = self._autopilot.compute_command(
                        vision=None,
                        dt=wall_dt,
                        manual_input=self._manual_keys,
                    )
                    self._last_command = cmd
                    if self._rc_driver is not None and self._rc_driver.is_connected:
                        self._autopilot.apply_to_car(self._rc_driver, cmd)
                    self._gauge_widget.update_controls(cmd.wheel_pct, cmd.speed_pct)
                return

            if snap is not None and snap.frame_id != self._last_rendered_frame_id:
                self._last_live_frame_id = snap.frame_id
                self._last_rendered_frame_id = snap.frame_id
                self._last_live_frame_mono = snap.timestamp_mono
                self._live_watchdog_tripped = False
                self._last_source_fps = snap.source_fps
                self._smoothed_fps = snap.fps
                self._last_command = snap.command
                self._last_raw_frame = snap.raw_frame
                self._last_overlay_frame = snap.overlay_frame
                if snap.vision is not None:
                    # Paint immediately when a new live frame_id arrives (zero artificial timer phase lag)
                    self._display_and_record(
                        raw_frame=snap.raw_frame,
                        overlay_frame=snap.overlay_frame,
                        vision=snap.vision,
                        cmd=snap.command,
                        remaining_sec=settings.RACE_DURATION_SEC,
                        laps=0,
                        off_track_count=0,
                        best_lap_sec=None,
                        elapsed_for_csv=None,
                        record_frame=False,
                        paint_now=True,
                    )
                    if self._live_grabber is not None:
                        self._set_status(
                            f"LIVE RC | Backend: {self._live_grabber.active_backend_label} | "
                            f"Capture: {self._live_grabber.capture_fps:.1f} FPS | "
                            f"Internal Age: {self._live_grabber.frame_age_ms:.1f} ms | "
                            f"Dropped: {self._live_grabber.dropped_frames_count}"
                        )
                return

        # No new fresh RTSP frame this tick: surface offline/reconnecting status cleanly
        if self._live_grabber is not None and not self._live_grabber.is_opened:
            err = self._live_grabber.last_error
            backend = self._live_grabber.active_backend_label
            rtsp_url = self._rtsp_input.text().strip() or settings.DEFAULT_RTSP_URL
            if err:
                self._video_label.setText(
                    f"Live RTSP Stream Offline [{backend}]\n({rtsp_url})\n"
                    f"{err}\nConnect laptop to RC Car WiFi — auto-retrying..."
                )
                self._set_status(
                    f"LIVE RC | Backend: {backend} | Offline: {err}"
                )

        # Manual UDP driving works seamlessly even while video stream is offline
        if self._autopilot.mode == settings.MODE_MANUAL:
            cmd = self._autopilot.compute_command(
                vision=None,
                dt=wall_dt,
                manual_input=self._manual_keys,
            )
            self._last_command = cmd
            if self._rc_driver is not None and self._rc_driver.is_connected:
                self._autopilot.apply_to_car(self._rc_driver, cmd)
            self._gauge_widget.update_controls(cmd.wheel_pct, cmd.speed_pct)
            return

        # Stale-frame safety watchdog in AUTONOMOUS mode prevents blind driving
        if (
            self._autopilot.mode == settings.MODE_AUTONOMOUS
            and (now - self._last_live_frame_mono) >= settings.LIVE_STREAM_WATCHDOG_TIMEOUT_SEC
        ):
            safe_cmd = ControlCommand(
                wheel_pct=settings.WHEEL_PERCENT_CENTER,
                speed_pct=settings.SPEED_PERCENT_MIN,
                mode=settings.MODE_AUTONOMOUS,
            )
            self._last_command = safe_cmd
            if self._rc_driver is not None and self._rc_driver.is_connected:
                self._autopilot.apply_to_car(self._rc_driver, safe_cmd)
            self._gauge_widget.update_controls(safe_cmd.wheel_pct, safe_cmd.speed_pct)
            if not self._live_watchdog_tripped:
                self._live_watchdog_tripped = True
                self._set_status(
                    "RTSP frame timeout — holding safe STOP (Wheel: 50%, Speed: 0%)"
                )

    def _render_current_sim_frame(self, step_sim: bool) -> None:
        """Run one Vision -> Autopilot -> AR Overlay -> SimCarInterface cycle.

        Description:
            Executes a single vision pass per frame so raw image, yellow AR
            centerline, and logged ``wheel,speed`` command stay causally
            synchronized on the exact same simulation frame. Only writes to
            ``RaceRecorder`` when simulation time advances (``step_sim=True``)
            so pausing never records duplicate frozen frames.

        Args:
            step_sim (bool): When True, applies control, records frame if active,
                and advances simulator physics by ``SIM_DT_SEC``.

        Returns:
            None.
        """
        current_snap = self._last_sim_snapshot
        raw_fpv = current_snap.fpv_frame
        state = current_snap.state

        paint_due = self._is_ui_paint_due(force_paint=not step_sim)
        want_debug = self._debug_chk.isChecked() and (paint_due or self._recorder.is_recording)
        vision = self._vision.process(
            raw_fpv,
            dt=settings.SIM_DT_SEC,
            build_debug_mask=want_debug,
        )
        cmd = self._autopilot.compute_command(
            vision=vision,
            dt=settings.SIM_DT_SEC,
            manual_input=self._manual_keys,
            is_off_track=state.is_off_track,
            off_track_side=state.cross_track_error_m,
            current_speed_mps=state.speed_mps,
        )
        self._last_command = cmd

        if paint_due or self._recorder.is_recording:
            overlay = self._renderer.render(
                frame_bgr=raw_fpv,
                vision=vision,
                wheel_pct=cmd.wheel_pct,
                speed_pct=cmd.speed_pct,
                fps=self._smoothed_fps,
                mode=cmd.mode,
                show_horizon=self._horizon_chk.isChecked(),
                show_debug_mask=self._debug_chk.isChecked(),
                drive_state=cmd.drive_state,
                corner_phase=cmd.corner_phase,
                speed_state=cmd.speed_state,
                upcoming_turn_label=cmd.upcoming_turn_label,
                turn_memory_active=cmd.turn_memory_active,
                control_tier=cmd.control_tier,
                nav_intent=cmd.nav_intent,
                nav_committed=cmd.nav_committed,
                nav_confidence=cmd.nav_confidence,
            )
            if self._sim.theme.name == settings.SIM_THEME_F1_GRAND_PRIX:
                overlay = FPVSimulatorRenderer.render_f1_broadcast_hud(
                    canvas=overlay,
                    state=state,
                    wheel_pct=cmd.wheel_pct,
                    speed_pct=cmd.speed_pct,
                    max_speed_mps=self._autopilot.chassis_profile.max_speed_mps,
                )
        else:
            overlay = raw_fpv

        painted = self._display_and_record(
            raw_frame=raw_fpv,
            overlay_frame=overlay,
            vision=vision,
            cmd=cmd,
            remaining_sec=state.remaining_time_sec,
            laps=state.laps_completed,
            off_track_count=state.off_track_violations,
            best_lap_sec=state.best_lap_time_sec,
            elapsed_for_csv=state.elapsed_time_sec if step_sim else None,
            record_frame=step_sim,
            paint_now=paint_due,
        )
        if painted:
            self._minimap_widget.update_minimap(current_snap.minimap_frame)

        if step_sim:
            self._autopilot.apply_to_car(self._sim, cmd)
            self._last_sim_snapshot = self._sim.step(dt=settings.SIM_DT_SEC)

    def _process_external_frame(
        self,
        raw_frame: np.ndarray,
        dt: float,
        drive_live_car: bool = False,
        force_paint: bool = False,
        frame_age_ms: Optional[float] = None,
    ) -> None:
        """Process a frame from a local video file or live RTSP camera stream with live latency feed.

        input: raw_frame (np.ndarray), dt (float), drive_live_car (bool), force_paint (bool), frame_age_ms (Optional[float])
        output: None
        """
        paint_due = self._is_ui_paint_due(force_paint=force_paint)
        need_overlay = paint_due or self._recorder.is_recording
        is_manual_live = (
            drive_live_car and self._autopilot.mode == settings.MODE_MANUAL
        )

        # In live MANUAL mode, transmit UDP immediately before any CV or GUI work
        if is_manual_live:
            cmd = self._autopilot.compute_command(
                vision=None,
                dt=dt,
                manual_input=self._manual_keys,
            )
            self._last_command = cmd
            if self._rc_driver is not None and self._rc_driver.is_connected:
                self._autopilot.apply_to_car(self._rc_driver, cmd)
            if not need_overlay:
                self._last_raw_frame = raw_frame
                return

        want_debug = self._debug_chk.isChecked() and need_overlay
        vision = self._vision.process(
            raw_frame,
            dt=dt,
            build_debug_mask=want_debug,
        )
        if not is_manual_live:
            if (
                drive_live_car
                and frame_age_ms is not None
                and self._profile.system_latency_ms <= 0.0
            ):
                measured_ms = min(
                    settings.MAX_SYSTEM_LATENCY_MS,
                    max(
                        self._profile.real_car_latency_ms,
                        float(frame_age_ms) + vision.processing_ms,
                    ),
                )
                self._autopilot.latency_compensator.set_latency_ms(measured_ms)
            cmd = self._autopilot.compute_command(
                vision=vision,
                dt=dt,
                manual_input=self._manual_keys,
            )
            self._last_command = cmd
            if drive_live_car and self._rc_driver is not None and self._rc_driver.is_connected:
                self._autopilot.apply_to_car(self._rc_driver, cmd)

        if need_overlay:
            overlay = self._renderer.render(
                frame_bgr=raw_frame,
                vision=vision,
                wheel_pct=cmd.wheel_pct,
                speed_pct=cmd.speed_pct,
                fps=self._smoothed_fps,
                mode=cmd.mode,
                show_horizon=self._horizon_chk.isChecked(),
                show_debug_mask=self._debug_chk.isChecked(),
                drive_state=cmd.drive_state,
                corner_phase=cmd.corner_phase,
                speed_state=cmd.speed_state,
                upcoming_turn_label=cmd.upcoming_turn_label,
                turn_memory_active=cmd.turn_memory_active,
                control_tier=cmd.control_tier,
                frame_age_ms=frame_age_ms,
                nav_intent=cmd.nav_intent,
                nav_committed=cmd.nav_committed,
                nav_confidence=cmd.nav_confidence,
            )
        else:
            overlay = raw_frame

        self._display_and_record(
            raw_frame=raw_frame,
            overlay_frame=overlay,
            vision=vision,
            cmd=cmd,
            remaining_sec=settings.RACE_DURATION_SEC,
            laps=0,
            off_track_count=0,
            best_lap_sec=None,
            elapsed_for_csv=None,
            paint_now=paint_due,
        )

    def _is_ui_paint_due(self, force_paint: bool = False) -> bool:
        """Return True when the throttled GUI repaint interval has elapsed.

        input: force_paint (bool)
        output: True if UI pixmap and sidebar gauges should repaint this tick
        """
        if force_paint or self._last_ui_paint_mono <= 0.0:
            return True
        interval_sec = float(settings.GUI_DISPLAY_INTERVAL_MS) / settings.MS_PER_SECOND
        return (time.monotonic() - self._last_ui_paint_mono) >= interval_sec

    def _display_and_record(
        self,
        raw_frame: np.ndarray,
        overlay_frame: np.ndarray,
        vision: VisionResult,
        cmd: ControlCommand,
        remaining_sec: float,
        laps: int,
        off_track_count: int,
        best_lap_sec: Optional[float],
        elapsed_for_csv: Optional[float],
        record_frame: bool = True,
        paint_now: bool = True,
    ) -> bool:
        """Record synchronized frames immediately and repaint Qt widgets at throttled rate.

        input: raw_frame (np.ndarray), overlay_frame (np.ndarray), vision (VisionResult), cmd (ControlCommand), remaining_sec (float), laps (int), off_track_count (int), best_lap_sec (Optional[float]), elapsed_for_csv (Optional[float]), record_frame (bool), paint_now (bool)
        output: True if Qt display widgets were repainted on this tick
        """
        self._last_raw_frame = raw_frame
        if paint_now or self._recorder.is_recording:
            self._last_overlay_frame = overlay_frame

        if record_frame and self._recorder.is_recording:
            self._recorder.write_frame(
                raw_frame_bgr=raw_frame,
                overlay_frame_bgr=overlay_frame,
                wheel_pct=cmd.wheel_pct,
                speed_pct=cmd.speed_pct,
                elapsed_time_sec=elapsed_for_csv,
                e_near=vision.e_near,
                e_far=vision.e_far,
                bend_metric=vision.bend_metric,
                confidence=vision.confidence,
                drive_state=cmd.speed_state,
            )

        if not paint_now:
            return False

        self._last_ui_paint_mono = time.monotonic()
        self._render_pixmap_to_label(overlay_frame)

        self._gauge_widget.update_controls(cmd.wheel_pct, cmd.speed_pct)
        pol_short = (
            "D/L"
            if vision.detected_polarity == settings.POLARITY_DARK_ON_LIGHT
            else "L/D"
        )
        prefix = "AUTO" if vision.polarity_setting == settings.POLARITY_AUTO else "MAN"
        self._telemetry_panel.update_metrics(
            remaining_sec=remaining_sec,
            laps=laps,
            fps=self._smoothed_fps,
            latency_ms=vision.processing_ms,
            polarity_text=f"{prefix} ({pol_short})",
            off_track_count=off_track_count,
            best_lap_sec=best_lap_sec,
        )
        self._telemetry_panel.update_badges(
            cmd.mode,
            is_recording=self._recorder.is_recording,
            drive_state=cmd.drive_state,
        )
        return True

    # ==========================================================================
    # HELPER SLOTS & GLOBAL KEYBOARD EVENT FILTER
    # ==========================================================================

    def _refresh_video_list(self) -> None:
        """Scan ``data/`` directory and populate the local video file dropdown.

        Description:
            Lists all supported video files (``.mp4``, ``.avi``, ``.mov``, ``.mkv``)
            sorted alphabetically.

        Args:
            None.

        Returns:
            None.
        """
        self._video_combo.blockSignals(True)
        self._video_combo.clear()
        if self._data_dir.exists():
            for path in sorted(self._data_dir.iterdir()):
                if (
                    path.is_file()
                    and path.suffix.lower() in settings.SUPPORTED_VIDEO_EXTENSIONS
                ):
                    self._video_combo.addItem(path.name, str(path))
        if self._video_combo.count() == 0:
            self._video_combo.addItem("(No videos in data/)", "")
        self._video_combo.blockSignals(False)

    def _on_video_selected(self, _name: str) -> None:
        """Open the newly selected video when in Video File source mode.

        Description:
            Responds to dropdown changes by switching ``VideoFilePlayer``.

        Args:
            _name (str): Selected filename label.

        Returns:
            None.
        """
        if self._active_source == settings.SOURCE_VIDEO_FILE:
            self._open_selected_video()

    def _open_selected_video(self) -> None:
        """Instantiate and open ``VideoFilePlayer`` for the selected file in ``data/``.

        Description:
            Resets vision/PID memory and decodes the first frame immediately.

        Args:
            None.

        Returns:
            None.
        """
        if self._video_player is not None:
            self._video_player.close()
            self._video_player = None

        file_path_str = self._video_combo.currentData()
        if not file_path_str:
            self._video_label.setText("Place .mp4 FPV recordings inside data/")
            self._set_status("No local video files found in data/")
            return

        player = VideoFilePlayer(file_path_str, loop=self._loop_chk.isChecked())
        if not player.open():
            self._video_label.setText(f"Failed to open video:\n{Path(file_path_str).name}")
            self._set_status(f"Failed to open video: {file_path_str}")
            return

        self._video_player = player
        self._last_source_fps = player.source_fps
        self._vision.reset()
        self._autopilot.reset()
        self._play_pause_btn.setText("Pause")
        pkt = player.next_frame()
        if pkt is not None:
            self._process_external_frame(
                pkt.frame,
                dt=1.0 / max(1.0, pkt.source_fps),
                force_paint=True,
            )
        self._set_status(f"Loaded video: {Path(file_path_str).name} ({player.source_fps:.1f} FPS)")

    def _reconnect_live_rc(self) -> None:
        """Connect process-isolated stream grabber, decoupled driving engine, and asymmetric UDP driver.

        input: none
        output: None
        """
        self._teardown_non_sim_sources()
        rtsp_url = self._rtsp_input.text().strip() or settings.DEFAULT_RTSP_URL

        driver = RCCarDriver()
        driver.update_calibration(
            steering_trim=self._profile.steering_trim,
            invert_steering=self._profile.invert_steering,
            steering_max_range=self._profile.steering_max_range,
            throttle_min_move_fwd=self._profile.throttle_min_move_fwd,
            throttle_min_move_rev=self._profile.throttle_min_move_rev,
            throttle_max_fwd=self._profile.throttle_max_fwd,
            steering_normal_left=self._profile.steering_normal_left,
            steering_normal_right=self._profile.steering_normal_right,
            steering_max_left=self._profile.steering_max_left,
            steering_max_right=self._profile.steering_max_right,
            steering_knee_threshold=self._profile.steering_knee_threshold,
        )
        driver.connect()
        self._rc_driver = driver

        self._last_live_frame_id = 0
        self._last_rendered_frame_id = 0
        self._last_live_frame_mono = time.monotonic()
        self._live_watchdog_tripped = False

        grabber = IsolatedStreamGrabber(
            source=rtsp_url,
            use_process=True,
            rtsp_backend=self._profile.rtsp_backend,
        )
        grabber.start(blocking=False)
        self._live_grabber = grabber
        active_backend = grabber.active_backend_label

        engine = AutonomousEngineLoop(
            grabber=grabber,
            vision=self._vision,
            autopilot=self._autopilot,
            car=driver,
            renderer=self._renderer,
            recorder=self._recorder,
            is_live_rc=True,
        )
        engine.set_overlay_flags(
            show_horizon=self._horizon_chk.isChecked(),
            show_debug_mask=self._debug_chk.isChecked(),
        )
        engine.start()
        self._driving_engine = engine

        self._video_label.setText(
            f"Connecting to Live RTSP Stream [{active_backend}]...\n({rtsp_url})\n"
            "Zero-Queue Decoder + Decoupled Engine Ready (MANUAL)"
        )
        self._set_status(
            f"LIVE RC | Backend: {active_backend} | Connecting... | "
            f"{self._profile.real_car_latency_ms:.0f}ms Latency Comp (MANUAL)"
        )

    def _teardown_non_sim_sources(self) -> None:
        """Safely release driving engine, VideoFilePlayer, IsolatedStreamGrabber, and RCCarDriver.

        input: none
        output: None
        """
        if self._driving_engine is not None:
            self._driving_engine.stop()
            self._driving_engine = None
        if self._video_player is not None:
            self._video_player.close()
            self._video_player = None
        if self._live_grabber is not None:
            self._live_grabber.stop()
            self._live_grabber = None
        if self._rc_driver is not None:
            self._rc_driver.disconnect()
            self._rc_driver = None

    def _on_loop_toggled(self, enabled: bool) -> None:
        """Sync loop checkbox state to the active ``VideoFilePlayer``.

        Description:
            Allows toggling continuous video looping on the fly.

        Args:
            enabled (bool): New loop toggle value.

        Returns:
            None.
        """
        if self._video_player is not None:
            self._video_player.loop = enabled

    def _on_recovery_toggled(self, enabled: bool) -> None:
        """Sync Auto-Recovery Reverse toggle with ``AutopilotController``.

        Description:
            Allows operators to opt into or out of controlled reverse recovery
            safely on both Simulation and Live RC Car hardware.

        Args:
            enabled (bool): True to allow controlled reverse recovery.

        Returns:
            None.
        """
        self._autopilot.set_auto_recovery_enabled(enabled)
        state_str = "ENABLED" if enabled else "DISABLED"
        self._set_status(f"Auto-Recovery Reverse {state_str}")

    def _render_pixmap_to_label(self, frame_bgr: np.ndarray) -> None:
        """Scale and render a BGR NumPy frame cleanly into ``_video_label``.

        Description:
            Preserves aspect ratio while filling the available viewport without
            forcing layout expansion or clipping neighboring controls.

        Args:
            frame_bgr (np.ndarray): BGR uint8 frame to display.

        Returns:
            None.
        """
        target_w = max(1, self._video_label.width())
        target_h = max(1, self._video_label.height())
        bgr = (
            frame_bgr
            if frame_bgr.flags["C_CONTIGUOUS"]
            else np.ascontiguousarray(frame_bgr)
        )
        h, w, ch = bgr.shape
        qimg = QImage(bgr.data, w, h, ch * w, QImage.Format.Format_BGR888)
        pix = QPixmap.fromImage(qimg).scaled(
            target_w,
            target_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._video_label.setPixmap(pix)

    def _on_master_speed_changed(self, speed_pct: int) -> None:
        """Scale simulator OR live-RC autonomous speeds and manual drive speed from Tab 1's slider.

        input: speed_pct (int) selected Master Drive Speed percentage in [20, 100]%
        output: None
        """
        is_live = self._active_source == settings.SOURCE_LIVE_RC_CAR
        self._manual_keys.speed_override_pct = float(speed_pct)
        updated = self._tuning_panel.apply_master_speed(float(speed_pct), is_live_rc=is_live)
        if is_live:
            self._dispatch_manual_live_udp_immediately()
            self._set_status(
                f"Live RC Speed set to {speed_pct}% "
                f"(Straight boost {updated.real_max_straight_speed_pct:.0f}%, "
                f"Corner {updated.real_min_curve_speed_pct:.0f}–{updated.real_max_safe_corner_speed_pct:.0f}%)"
            )
        else:
            self._set_status(
                f"Drive Speed set to {speed_pct}% "
                f"(Straight max {updated.max_straight_speed_pct:.0f}%, "
                f"Curve min {updated.min_curve_speed_pct:.0f}%)"
            )

    def _on_profile_changed(self, profile: TunableProfile) -> None:
        """Propagate live tuning slider changes immediately to vision & control.

        Description:
            Updates ``ColorAgnosticVisionPipeline``, ``AutopilotController``,
            and keeps Tab 1's ``MasterSpeedPanel`` synced cleanly.

        Args:
            profile (TunableProfile): Validated parameter profile from ``TuningPanel``.

        Returns:
            None.
        """
        self._profile = profile
        if self._driving_engine is not None:
            self._driving_engine.update_profile(profile)
        else:
            self._vision.update_profile(profile)
            self._autopilot.update_profile(profile)
        if self._rc_driver is not None:
            self._rc_driver.update_calibration(
                steering_trim=profile.steering_trim,
                invert_steering=profile.invert_steering,
                steering_max_range=profile.steering_max_range,
                throttle_min_move_fwd=profile.throttle_min_move_fwd,
                throttle_min_move_rev=profile.throttle_min_move_rev,
                throttle_max_fwd=profile.throttle_max_fwd,
                steering_normal_left=profile.steering_normal_left,
                steering_normal_right=profile.steering_normal_right,
                steering_max_left=profile.steering_max_left,
                steering_max_right=profile.steering_max_right,
                steering_knee_threshold=profile.steering_knee_threshold,
            )
        is_live = self._active_source == settings.SOURCE_LIVE_RC_CAR
        synced_master = (
            profile.real_target_cruise_speed_pct
            if is_live
            else profile.target_cruise_speed_pct
        )
        self._master_speed_panel.set_master_speed(
            int(round(synced_master)),
            emit=False,
        )
        self._manual_keys.speed_override_pct = float(self._master_speed_panel.speed_value)

    def _update_source_controls_visibility(self) -> None:
        """Show only the contextual controls relevant to the active source.

        Description:
            Displays Theme selector in Simulation, Video dropdown + Loop in
            Video File mode, and RTSP URL + Reconnect in Live RC Car mode.

        Args:
            None.

        Returns:
            None.
        """
        is_sim = self._active_source == settings.SOURCE_SIMULATION
        is_vid = self._active_source == settings.SOURCE_VIDEO_FILE
        is_live = self._active_source == settings.SOURCE_LIVE_RC_CAR

        self._theme_combo.setVisible(is_sim)
        self._video_combo.setVisible(is_vid)
        self._rtsp_input.setVisible(is_live)
        self._connect_live_btn.setVisible(is_live)

        self._play_pause_btn.setEnabled(is_sim or is_vid)
        self._step_btn.setEnabled(is_sim or is_vid)
        self._replay_btn.setEnabled(is_sim or is_vid)
        self._loop_chk.setVisible(is_vid)

    def _update_mode_button_style(self) -> None:
        """Sync mode toggle button label and color with active autopilot mode.

        Description:
            Visually differentiates AUTONOMOUS (green), MANUAL (amber), and
            STOPPED (red resume prompt).

        Args:
            None.

        Returns:
            None.
        """
        mode = self._autopilot.mode
        if mode == settings.MODE_AUTONOMOUS:
            self._mode_btn.setText("MODE: AUTONOMOUS (M)")
            self._mode_btn.setStyleSheet(
                f"background-color: {theme.BG_MODE_AUTO}; "
                f"border: 1px solid {theme.ACCENT_GREEN}; color: {theme.TEXT_MODE_AUTO};"
            )
        elif mode == settings.MODE_MANUAL:
            self._mode_btn.setText("MODE: MANUAL [WASD] (M)")
            self._mode_btn.setStyleSheet(
                f"background-color: {theme.BG_MODE_MANUAL}; "
                f"border: 1px solid {theme.ACCENT_AMBER}; color: {theme.TEXT_MODE_MANUAL};"
            )
        else:
            self._mode_btn.setText("STOPPED — Click to Resume MANUAL")
            self._mode_btn.setStyleSheet(
                f"background-color: {theme.BG_MODE_STOP}; "
                f"border: 1px solid {theme.ACCENT_RED}; color: {theme.TEXT_MODE_STOP};"
            )
        self._telemetry_panel.update_badges(
            mode,
            is_recording=self._recorder.is_recording,
            drive_state=self._autopilot.drive_state,
        )

    def _set_status(self, message: str) -> None:
        """Update the bottom Mission Control status banner text.

        Description:
            Provides immediate visual confirmation for user actions.

        Args:
            message (str): Human-readable status string.

        Returns:
            None.
        """
        self._status_bar_lbl.setText(message)

    def _dispatch_manual_live_udp_immediately(self) -> None:
        """Send manual UDP drive command immediately on keypress without waiting for video ticks.

        input: none
        output: None
        """
        self._manual_keys.speed_override_pct = float(self._master_speed_panel.speed_value)
        if self._driving_engine is not None:
            self._driving_engine.set_manual_input(self._manual_keys)
        if (
            self._active_source != settings.SOURCE_LIVE_RC_CAR
            or self._autopilot.mode != settings.MODE_MANUAL
        ):
            return
        cmd = self._autopilot.compute_command(
            vision=None,
            dt=settings.MANUAL_UDP_IMMEDIATE_DT_SEC,
            manual_input=self._manual_keys,
        )
        self._last_command = cmd
        if self._rc_driver is not None and self._rc_driver.is_connected:
            self._autopilot.apply_to_car(self._rc_driver, cmd)
        self._gauge_widget.update_controls(cmd.wheel_pct, cmd.speed_pct)

    @staticmethod
    def _resolve_physical_key(event: QKeyEvent) -> int:
        """Map Qt key, Windows physical hardware scan code, or virtual key to a layout-independent Qt.Key.

        input: event (QKeyEvent) incoming keyboard press or release event
        output: normalized integer Qt.Key value (works on Hebrew, English, or any keyboard layout)
        """
        key = int(event.key())
        known_qt_keys = (
            int(Qt.Key.Key_Space),
            int(Qt.Key.Key_Escape),
            int(Qt.Key.Key_M),
            int(Qt.Key.Key_W),
            int(Qt.Key.Key_Up),
            int(Qt.Key.Key_S),
            int(Qt.Key.Key_Down),
            int(Qt.Key.Key_A),
            int(Qt.Key.Key_Left),
            int(Qt.Key.Key_D),
            int(Qt.Key.Key_Right),
        )
        if key in known_qt_keys:
            return key

        scancode = int(event.nativeScanCode())
        scancode_map = {
            settings.WIN_SCANCODE_W: int(Qt.Key.Key_W),
            settings.WIN_SCANCODE_A: int(Qt.Key.Key_A),
            settings.WIN_SCANCODE_S: int(Qt.Key.Key_S),
            settings.WIN_SCANCODE_D: int(Qt.Key.Key_D),
            settings.WIN_SCANCODE_M: int(Qt.Key.Key_M),
        }
        if scancode in scancode_map:
            return scancode_map[scancode]

        vk = int(event.nativeVirtualKey())
        vk_map = {
            settings.WIN_VK_W: int(Qt.Key.Key_W),
            settings.WIN_VK_A: int(Qt.Key.Key_A),
            settings.WIN_VK_S: int(Qt.Key.Key_S),
            settings.WIN_VK_D: int(Qt.Key.Key_D),
            settings.WIN_VK_M: int(Qt.Key.Key_M),
        }
        return vk_map.get(vk, key)

    def _reset_manual_keys_safe_stop(self) -> None:
        """Zero manual throttle and center steering immediately when window loses keyboard focus.

        input: none
        output: None
        """
        had_active = (
            self._manual_keys.forward
            or self._manual_keys.backward
            or self._manual_keys.left
            or self._manual_keys.right
        )
        self._manual_keys = ManualInputState(
            speed_override_pct=float(self._master_speed_panel.speed_value)
        )
        if had_active or self._autopilot.mode == settings.MODE_MANUAL:
            self._dispatch_manual_live_udp_immediately()

    def focusOutEvent(self, event: QFocusEvent) -> None:
        """Safely zero manual throttle and center steering whenever the dashboard loses focus.

        input: event (QFocusEvent) Qt focus-out event
        output: None
        """
        self._reset_manual_keys_safe_stop()
        super().focusOutEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Capture layout-independent WASD/Arrow, Mode (M), Emergency Stop (SPACE/ESC), and focus-loss events.

        input: watched (QObject) target Qt object, event (QEvent) incoming Qt event
        output: True if the event was consumed, False to propagate normally
        """
        if event.type() == QEvent.Type.WindowDeactivate:
            self._reset_manual_keys_safe_stop()
            return super().eventFilter(watched, event)

        if event.type() not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            return super().eventFilter(watched, event)

        # Allow normal typing when editing RTSP URL text field (except ESC emergency stop)
        if isinstance(self.focusWidget(), QLineEdit):
            key_ev = event
            if isinstance(key_ev, QKeyEvent) and key_ev.key() != Qt.Key.Key_Escape:
                return super().eventFilter(watched, event)

        if not isinstance(event, QKeyEvent):
            return super().eventFilter(watched, event)

        key = self._resolve_physical_key(event)
        is_press = event.type() == QEvent.Type.KeyPress

        if key in (int(Qt.Key.Key_Space), int(Qt.Key.Key_Escape)):
            if is_press:
                self.trigger_emergency_stop()
            return True

        if is_press and not event.isAutoRepeat() and key == int(Qt.Key.Key_M):
            self.toggle_driving_mode()
            self._dispatch_manual_live_udp_immediately()
            return True

        if key in (
            int(Qt.Key.Key_W),
            int(Qt.Key.Key_Up),
            int(Qt.Key.Key_S),
            int(Qt.Key.Key_Down),
            int(Qt.Key.Key_A),
            int(Qt.Key.Key_Left),
            int(Qt.Key.Key_D),
            int(Qt.Key.Key_Right),
        ):
            # Ignore OS key-repeat Release/Press pairs so holding a drive key never stutters STOP/GO
            if event.isAutoRepeat():
                return True

        changed = False
        if key in (int(Qt.Key.Key_W), int(Qt.Key.Key_Up)):
            changed = self._manual_keys.forward != is_press
            self._manual_keys.forward = is_press
        elif key in (int(Qt.Key.Key_S), int(Qt.Key.Key_Down)):
            changed = self._manual_keys.backward != is_press
            self._manual_keys.backward = is_press
        elif key in (int(Qt.Key.Key_A), int(Qt.Key.Key_Left)):
            changed = self._manual_keys.left != is_press
            self._manual_keys.left = is_press
        elif key in (int(Qt.Key.Key_D), int(Qt.Key.Key_Right)):
            changed = self._manual_keys.right != is_press
            self._manual_keys.right = is_press
        else:
            return super().eventFilter(watched, event)

        if changed:
            self._dispatch_manual_live_udp_immediately()
        return True

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Rescale active FPV frame cleanly whenever the user resizes or maximizes.

        Description:
            Ensures the FPV viewport expands immediately when entering full-screen
            or maximized laptop display modes without waiting for the next frame.

        Args:
            event (QResizeEvent): Qt window resize event.

        Returns:
            None.
        """
        super().resizeEvent(event)
        if self._last_overlay_frame is not None:
            self._render_pixmap_to_label(self._last_overlay_frame)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Cleanly halt timers, finalize recordings, and safely stop RC car on exit.

        Description:
            Guarantees zero leaked threads, cleanly flushed MP4/CSV files, and
            10x stop+center UDP packets on window close.

        Args:
            event (QCloseEvent): Qt window close event.

        Returns:
            None.
        """
        self._timer_running = False
        self._timer.stop()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)

        if self._recorder.is_recording:
            self._recorder.stop()
        self._teardown_non_sim_sources()
        self._sim.disconnect()
        super().closeEvent(event)
