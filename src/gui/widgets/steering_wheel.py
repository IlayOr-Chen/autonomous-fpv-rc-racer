"""Animated rotating steering wheel graphic and digital speedometer widget.

Description:
    Renders a custom QPainter Tesla-style futuristic steering wheel that
    physically rotates in real time with ``Wheel: XX%`` (50% center, <50% left,
    >50% right) alongside an animated radial/digital speedometer gauge for
    ``Speed: XX%``.
"""

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from src.config import settings
from src.gui import theme


class _SteeringWheelCanvas(QWidget):
    """QPainter canvas drawing a glowing animated steering wheel.

    Description:
        Rotates smoothly between ``-GUI_STEERING_MAX_VISUAL_DEG`` (0% wheel)
        and ``+GUI_STEERING_MAX_VISUAL_DEG`` (100% wheel) with a bright yellow
        top orientation marker.
    """

    def __init__(self) -> None:
        """Initialize neutral centered steering canvas.

        Description:
            Fixes square canvas size from centralized GUI settings.

        Args:
            None.

        Returns:
            None.
        """
        super().__init__()
        size = settings.GUI_STEERING_WHEEL_SIZE_PX
        self.setFixedSize(size, size)
        self._wheel_pct: float = settings.WHEEL_PERCENT_CENTER

    def set_wheel_pct(self, wheel_pct: float) -> None:
        """Update steering percentage and trigger smooth canvas repaint.

        Description:
            Clamps input into [0.0, 100.0]% and queues Qt repaint.

        Args:
            wheel_pct (float): Current steering percentage.

        Returns:
            None.
        """
        self._wheel_pct = max(
            settings.WHEEL_PERCENT_MIN,
            min(settings.WHEEL_PERCENT_MAX, float(wheel_pct)),
        )
        self.update()

    def paintEvent(self, event: object) -> None:
        """Render the rotating Tesla-style steering wheel using anti-aliased QPainter.

        Description:
            Draws outer halo ring, rotated rim, three sporty spokes, top yellow
            center-stripe indicator, and center Autopilot hub.

        Args:
            event (object): Qt paint event object.

        Returns:
            None.
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        cx, cy = w * 0.5, h * 0.5
        radius = min(w, h) * theme.WHEEL_RADIUS_RATIO

        # Subtle background gauge arc
        painter.setPen(QPen(QColor(theme.BORDER_SUBTLE), theme.WHEEL_HALO_PEN_WIDTH_PX))
        halo_r = radius + theme.WHEEL_HALO_EXTRA_RADIUS_PX
        painter.drawEllipse(QPointF(cx, cy), halo_r, halo_r)

        # Compute rotation angle in degrees (50% = 0 deg)
        norm = (self._wheel_pct - settings.WHEEL_PERCENT_CENTER) / settings.WHEEL_PERCENT_CENTER
        angle_deg = norm * settings.GUI_STEERING_MAX_VISUAL_DEG

        painter.save()
        painter.translate(cx, cy)
        painter.rotate(angle_deg)

        # Outer steering rim
        painter.setPen(QPen(QColor(theme.ACCENT_CYAN), theme.WHEEL_RIM_PEN_WIDTH_PX))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(0.0, 0.0), radius, radius)

        # Three sporty spokes (left, right, bottom)
        spoke_pen = QPen(
            QColor(theme.STEERING_SPOKE_COLOR),
            theme.WHEEL_SPOKE_PEN_WIDTH_PX,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
        )
        painter.setPen(spoke_pen)
        rim_inset = theme.WHEEL_SPOKE_RIM_INSET_PX
        hub_off = theme.WHEEL_SPOKE_HUB_OFFSET_PX
        painter.drawLine(QPointF(-radius + rim_inset, 2.0), QPointF(-hub_off, 2.0))
        painter.drawLine(QPointF(hub_off, 2.0), QPointF(radius - rim_inset, 2.0))
        painter.drawLine(QPointF(0.0, hub_off), QPointF(0.0, radius - rim_inset))

        # Bright yellow 12-o'clock orientation marker on rim
        painter.setPen(
            QPen(
                QColor(theme.ACCENT_YELLOW),
                theme.WHEEL_MARKER_PEN_WIDTH_PX,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        painter.drawLine(
            QPointF(0.0, -radius - 2.0),
            QPointF(0.0, -radius + theme.WHEEL_MARKER_INNER_LEN_PX),
        )

        # Center hub
        painter.setPen(QPen(QColor(theme.ACCENT_CYAN), 2))
        painter.setBrush(QColor(theme.BG_CARD))
        painter.drawEllipse(
            QPointF(0.0, 0.0),
            theme.WHEEL_HUB_RADIUS_PX,
            theme.WHEEL_HUB_RADIUS_PX,
        )

        painter.restore()
        painter.end()


class _SpeedometerCanvas(QWidget):
    """QPainter radial digital speedometer gauge for ``Speed: XX%``.

    Description:
        Draws a 240-degree futuristic telemetry arc filling proportionally to
        throttle percentage with dynamic color feedback (cyan/green/amber/red).
    """

    def __init__(self) -> None:
        """Initialize speedometer gauge canvas at 0%.

        Description:
            Matches steering wheel height for balanced sidebar symmetry.

        Args:
            None.

        Returns:
            None.
        """
        super().__init__()
        size = settings.GUI_STEERING_WHEEL_SIZE_PX
        self.setFixedSize(size, size)
        self._speed_pct: float = settings.SPEED_PERCENT_MIN

    def set_speed_pct(self, speed_pct: float) -> None:
        """Update displayed speed percentage and repaint arc.

        Description:
            Accepts forward [0, 100]% and manual reverse values.

        Args:
            speed_pct (float): Current throttle percentage.

        Returns:
            None.
        """
        self._speed_pct = float(speed_pct)
        self.update()

    def paintEvent(self, event: object) -> None:
        """Render the 240-degree speedometer arc and crisp digital readout.

        Description:
            Paints background track arc, active speed arc, numeric percentage,
            and ``SPEED`` subtitle.

        Args:
            event (object): Qt paint event object.

        Returns:
            None.
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        margin = theme.SPEEDO_MARGIN_PX
        rect = QRectF(
            margin,
            margin,
            float(self.width()) - 2.0 * margin,
            float(self.height()) - 2.0 * margin,
        )

        start_angle_16 = theme.SPEEDO_START_ANGLE_DEG * theme.QT_ANGLE_UNIT_SCALE
        full_span_16 = theme.SPEEDO_FULL_SPAN_DEG * theme.QT_ANGLE_UNIT_SCALE

        # Track arc
        painter.setPen(
            QPen(
                QColor(theme.BORDER_SUBTLE),
                theme.SPEEDO_ARC_PEN_WIDTH_PX,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        painter.drawArc(rect, start_angle_16, full_span_16)

        # Active speed arc
        max_spd = settings.SPEED_PERCENT_MAX
        mag = min(max_spd, abs(self._speed_pct)) / max_spd
        if self._speed_pct < 0.0:
            arc_color = QColor(theme.ACCENT_AMBER)
        elif mag > theme.SPEEDO_HIGH_SPEED_RATIO:
            arc_color = QColor(theme.ACCENT_GREEN)
        else:
            arc_color = QColor(theme.ACCENT_CYAN)

        active_span_16 = int(round(full_span_16 * mag))
        if abs(active_span_16) > 0:
            painter.setPen(
                QPen(
                    arc_color,
                    theme.SPEEDO_ARC_PEN_WIDTH_PX,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            painter.drawArc(rect, start_angle_16, active_span_16)

        # Digital readout
        painter.setPen(QColor(theme.TEXT_PRIMARY))
        painter.setFont(QFont("Segoe UI", theme.SPEEDO_VALUE_FONT_PT, QFont.Weight.Bold))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{self._speed_pct:4.0f}%")

        sub_rect = QRectF(
            rect.x(),
            rect.y() + rect.height() * theme.SPEEDO_SUBLABEL_Y_RATIO,
            rect.width(),
            theme.SPEEDO_SUBLABEL_HEIGHT_PX,
        )
        painter.setPen(QColor(theme.TEXT_MUTED))
        painter.setFont(QFont("Segoe UI", theme.SPEEDO_SUBLABEL_FONT_PT, QFont.Weight.Bold))
        sub_label = "REVERSE" if self._speed_pct < 0.0 else "SPEED"
        painter.drawText(sub_rect, Qt.AlignmentFlag.AlignCenter, sub_label)

        painter.end()


class SteeringWheelGaugeWidget(QFrame):
    """Combined card hosting the rotating steering wheel and digital speedometer.

    Description:
        Provides a single ``update_controls(wheel_pct, speed_pct)`` entry point
        for updating both visual gauges and digital telemetry labels together.
    """

    def __init__(self) -> None:
        """Construct the Steering & Speed telemetry card layout.

        Description:
            Places the animated wheel on the left and radial speedometer on the
            right inside a styled dark card.

        Args:
            None.

        Returns:
            None.
        """
        super().__init__()
        self.setObjectName("Card")

        root = QVBoxLayout(self)
        root.setContentsMargins(
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
            theme.CARD_MARGIN_H_PX,
            theme.CARD_MARGIN_V_PX,
        )
        root.setSpacing(theme.CARD_SPACING_TIGHT_PX)

        title = QLabel("ACTUATOR TELEMETRY")
        title.setObjectName("SectionTitle")
        root.addWidget(title)

        gauges_row = QHBoxLayout()
        gauges_row.setSpacing(theme.GAUGE_ROW_SPACING_PX)

        wheel_col = QVBoxLayout()
        wheel_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._wheel_canvas = _SteeringWheelCanvas()
        self._wheel_label = QLabel("Wheel: 50.0%")
        self._wheel_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._wheel_label.setStyleSheet(
            f"color: {theme.ACCENT_YELLOW}; font-weight: 700; background: transparent;"
        )
        wheel_col.addWidget(self._wheel_canvas)
        wheel_col.addWidget(self._wheel_label)

        speed_col = QVBoxLayout()
        speed_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._speed_canvas = _SpeedometerCanvas()
        self._speed_label = QLabel("Speed:  0.0%")
        self._speed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._speed_label.setStyleSheet(
            f"color: {theme.ACCENT_CYAN}; font-weight: 700; background: transparent;"
        )
        speed_col.addWidget(self._speed_canvas)
        speed_col.addWidget(self._speed_label)

        gauges_row.addLayout(wheel_col)
        gauges_row.addLayout(speed_col)
        root.addLayout(gauges_row)

    def update_controls(self, wheel_pct: float, speed_pct: float) -> None:
        """Refresh steering wheel rotation, speedometer arc, and numeric labels.

        Description:
            Updates both custom QPainter gauges in one synchronous call.

        Args:
            wheel_pct (float): Current steering percentage [0.0, 100.0].
            speed_pct (float): Current speed percentage.

        Returns:
            None.
        """
        self._wheel_canvas.set_wheel_pct(wheel_pct)
        self._speed_canvas.set_speed_pct(speed_pct)
        self._wheel_label.setText(f"Wheel: {wheel_pct:5.1f}%")
        self._speed_label.setText(f"Speed: {speed_pct:5.1f}%")
