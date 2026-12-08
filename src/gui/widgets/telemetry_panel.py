"""Race timer, lap counter, and color-coded status badge telemetry panel.

Description:
    Displays the 60-second race countdown timer, completed laps, best lap,
    cross-track error, FPS/latency, active polarity, and live status badges
    (`AUTONOMOUS`, `MANUAL`, `STOPPED`, `RECORDING`).
"""

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout

from src.config import settings
from src.gui import theme


class TelemetryPanel(QFrame):
    """Mission Control race clock, lap counter, and mode/recording badge card.

    Description:
        Provides clear at-a-glance status feedback during live demos, video
        replays, and 60-second autonomous racing runs.
    """

    def __init__(self) -> None:
        """Construct the status badge strip and telemetry metric grid.

        Description:
            Builds styled pills for driving mode and recording state plus a
            2x3 metric grid for timer, laps, FPS, latency, polarity, and CTE.

        Args:
            None.

        Returns:
            None.
        """
        super().__init__()
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
        )
        layout.setSpacing(theme.CARD_SPACING_NORMAL_PX)

        title = QLabel("RACE STATUS & TELEMETRY")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        # Status badges row (Mode, Driving State, Recording)
        badge_row = QHBoxLayout()
        badge_row.setSpacing(theme.CARD_SPACING_TIGHT_PX)
        self._mode_badge = QLabel(settings.MODE_AUTONOMOUS)
        self._mode_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._state_badge = QLabel(settings.DRIVE_STATE_NORMAL)
        self._state_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._rec_badge = QLabel("STANDBY")
        self._rec_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge_row.addWidget(self._mode_badge, stretch=1)
        badge_row.addWidget(self._state_badge, stretch=1)
        badge_row.addWidget(self._rec_badge, stretch=1)
        layout.addLayout(badge_row)

        # Metric grid
        grid = QGridLayout()
        grid.setHorizontalSpacing(theme.METRIC_GRID_H_SPACING_PX)
        grid.setVerticalSpacing(theme.METRIC_GRID_V_SPACING_PX)

        self._timer_val = self._add_metric(grid, 0, 0, "RACE TIMER", "60.0 s")
        self._laps_val = self._add_metric(grid, 0, 1, "LAPS", "0")
        self._fps_val = self._add_metric(grid, 1, 0, "FPS / LATENCY", "0.0 / 0.0ms")
        self._offtrack_val = self._add_metric(grid, 1, 1, "OFF-TRACK", "0")
        self._polarity_val = self._add_metric(grid, 2, 0, "POLARITY", "AUTO")
        self._best_lap_val = self._add_metric(grid, 2, 1, "BEST LAP", "--")

        layout.addLayout(grid)
        self.update_badges(mode=settings.MODE_AUTONOMOUS, is_recording=False)

    @staticmethod
    def _add_metric(
        grid: QGridLayout,
        row: int,
        col: int,
        label_text: str,
        initial_val: str,
    ) -> QLabel:
        """Create one labeled telemetry cell inside the grid.

        Description:
            Packs a muted uppercase caption above a bold value readout.

        Args:
            grid (QGridLayout): Parent grid layout.
            row (int): Target grid row.
            col (int): Target grid column.
            label_text (str): Metric caption text.
            initial_val (str): Default formatted metric value.

        Returns:
            QLabel: Value label reference for dynamic updates.
        """
        cell = QFrame()
        cell.setStyleSheet(
            f"background-color: {theme.BG_CARD}; border-radius: 6px; padding: 4px;"
        )
        vbox = QVBoxLayout(cell)
        vbox.setContentsMargins(
            theme.METRIC_CELL_MARGIN_H_PX,
            theme.METRIC_CELL_MARGIN_V_PX,
            theme.METRIC_CELL_MARGIN_H_PX,
            theme.METRIC_CELL_MARGIN_V_PX,
        )
        vbox.setSpacing(1)

        lbl = QLabel(label_text)
        lbl.setObjectName("MetricLabel")
        val = QLabel(initial_val)
        val.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY}; font-size: 12px; font-weight: 700; background: transparent;"
        )
        vbox.addWidget(lbl)
        vbox.addWidget(val)
        grid.addWidget(cell, row, col)
        return val

    def update_badges(
        self,
        mode: str,
        is_recording: bool,
        drive_state: str = settings.DRIVE_STATE_NORMAL,
    ) -> None:
        """Update the color-coded driving mode, FSM state, and recording pills.

        Description:
            Colors ``AUTONOMOUS`` green, ``MANUAL`` amber, ``STOPPED`` red,
            renders the active state machine label (``NORMAL_DRIVE``,
            ``STABILIZE``, ``RECOVERY_REVERSE``, ``REACQUIRE``), and highlights
            ``RECORDING`` in bold crimson when active.

        Args:
            mode (str): Active control mode string.
            is_recording (bool): True while ``RaceRecorder`` is writing files.
            drive_state (str): Active autonomous driving state machine label.

        Returns:
            None.
        """
        if mode == settings.MODE_AUTONOMOUS:
            bg, border = theme.BG_MODE_AUTO, theme.ACCENT_GREEN
        elif mode == settings.MODE_MANUAL:
            bg, border = theme.BG_MODE_MANUAL, theme.ACCENT_AMBER
        else:
            bg, border = theme.BG_MODE_STOP, theme.ACCENT_RED

        self._mode_badge.setText(mode)
        self._mode_badge.setStyleSheet(
            f"background-color: {bg}; border: 1px solid {border}; "
            f"border-radius: 6px; padding: 4px; font-size: 10px; font-weight: 800; color: {theme.TEXT_WHITE};"
        )

        state_short_map = {
            settings.DRIVE_STATE_NORMAL: ("DRIVE", theme.BG_CARD, theme.ACCENT_CYAN),
            settings.DRIVE_STATE_STABILIZE: ("STABILIZE", theme.BG_MODE_MANUAL, theme.ACCENT_AMBER),
            settings.DRIVE_STATE_RECOVERY_REVERSE: ("RECOVERY", theme.BG_MODE_STOP, theme.ACCENT_RED),
            settings.DRIVE_STATE_REACQUIRE: ("REACQUIRE", theme.BG_MODE_MANUAL, theme.ACCENT_YELLOW),
        }
        st_lbl, st_bg, st_border = state_short_map.get(
            drive_state,
            (drive_state, theme.BG_CARD, theme.BORDER_SUBTLE),
        )
        self._state_badge.setText(st_lbl)
        self._state_badge.setStyleSheet(
            f"background-color: {st_bg}; border: 1px solid {st_border}; "
            f"border-radius: 6px; padding: 4px; font-size: 10px; font-weight: 800; color: {theme.TEXT_WHITE};"
        )

        if is_recording:
            self._rec_badge.setText("REC ON")
            self._rec_badge.setStyleSheet(
                f"background-color: {theme.BG_MODE_STOP}; border: 1px solid {theme.ACCENT_RED}; "
                f"border-radius: 6px; padding: 4px; font-size: 10px; font-weight: 800; color: {theme.TEXT_MODE_STOP};"
            )
        else:
            self._rec_badge.setText("REC IDLE")
            self._rec_badge.setStyleSheet(
                f"background-color: {theme.BG_CARD}; border: 1px solid {theme.BORDER_SUBTLE}; "
                f"border-radius: 6px; padding: 4px; font-size: 10px; font-weight: 700; color: {theme.TEXT_MUTED};"
            )

    def update_metrics(
        self,
        remaining_sec: float,
        laps: int,
        fps: float,
        latency_ms: float,
        polarity_text: str,
        off_track_count: int = 0,
        best_lap_sec: Optional[float] = None,
    ) -> None:
        """Refresh all live telemetry numbers in the dashboard card.

        Description:
            Formats race countdown, lap counter, throughput, polarity, and
            safety counters cleanly.

        Args:
            remaining_sec (float): Seconds remaining in 60s race window.
            laps (int): Completed lap count.
            fps (float): Instantaneous/smoothed frame rate.
            latency_ms (float): Vision processing time in milliseconds.
            polarity_text (str): Compact polarity string (e.g. ``AUTO (D/L)``).
            off_track_count (int): Total off-track violation events.
            best_lap_sec (Optional[float]): Fastest lap duration, if available.

        Returns:
            None.
        """
        self._timer_val.setText(f"{remaining_sec:4.1f} s")
        self._laps_val.setText(str(laps))
        self._fps_val.setText(f"{fps:4.1f} / {latency_ms:4.1f}ms")
        self._polarity_val.setText(polarity_text)
        self._offtrack_val.setText(str(off_track_count))
        self._best_lap_val.setText(
            f"{best_lap_sec:4.2f} s" if best_lap_sec and best_lap_sec > 0.0 else "--"
        )
