"""2D Bird's-Eye View mini-map display widget for Simulation mode.

Description:
    Converts OpenCV BGR mini-map frames rendered by ``FPVSimulatorRenderer``
    into sharp PyQt6 QPixmaps and shows a clean standby placeholder when
    running on Video File or Live RC Car sources.
"""

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout

from src.config import settings
from src.gui import theme


class MiniMapWidget(QFrame):
    """Sidebar card displaying the live 2D top-down track mini-map.

    Description:
        Active in Simulation mode to visualize real-time vehicle pose, heading
        arrow, start/finish line, and driven trajectory trail.
    """

    def __init__(self) -> None:
        """Initialize the 2D mini-map card with standby label.

        Description:
            Fixes square display area matching ``SIM_MINIMAP_SIZE_PX``.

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
        layout.setSpacing(theme.CARD_SPACING_TIGHT_PX)

        title = QLabel("2D BIRD'S-EYE MINI-MAP")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        self._image_label = QLabel("Active in Simulation Mode")
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        size = settings.GUI_MINIMAP_DISPLAY_SIZE_PX
        self._image_label.setFixedSize(size, size)
        self._image_label.setStyleSheet(
            f"background-color: {theme.BG_CARD}; border: 1px solid {theme.BORDER_SUBTLE}; "
            f"border-radius: 6px; color: {theme.TEXT_MUTED};"
        )
        layout.addWidget(self._image_label, alignment=Qt.AlignmentFlag.AlignCenter)

    def update_minimap(self, minimap_bgr: np.ndarray) -> None:
        """Display an updated 2D top-down BGR mini-map image.

        Description:
            Converts OpenCV BGR bytes safely into an owned RGB ``QImage`` and
            renders it onto the widget label.

        Args:
            minimap_bgr (np.ndarray): Square BGR uint8 image from simulator.

        Returns:
            None.
        """
        rgb = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self._image_label.width(),
            self._image_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._image_label.setPixmap(pix)

    def set_standby(self, message: str = "Mini-Map active in Simulation Mode") -> None:
        """Clear mini-map pixmap and show a sleek standby message.

        Description:
            Displayed cleanly when switched to Video File or Live RC Car source.

        Args:
            message (str): Standby caption text.

        Returns:
            None.
        """
        self._image_label.setPixmap(QPixmap())
        self._image_label.setText(message)
