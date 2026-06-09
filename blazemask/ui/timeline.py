from PyQt6.QtWidgets import QScrollArea, QWidget, QHBoxLayout, QLabel
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QPainter, QColor
import numpy as np

from blazemask.ui.styles import PANEL_BG_COLOR, create_shadow_effect, ACCENT_COLOR

class TimelineItem(QLabel):
    frameSelected = pyqtSignal(int)

    def __init__(self, index: int, frame: np.ndarray):
        super().__init__()
        self.index = index
        self.has_mask = False
        self.setFixedSize(80, 60)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("border: 1px solid #333; border-radius: 4px;")

        # Convert frame to QPixmap
        h, w, c = frame.shape
        bytes_per_line = 3 * w
        # Assuming BGR from OpenCV
        qimg = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(qimg).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.base_pixmap = pixmap
        self.setPixmap(self.base_pixmap)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.frameSelected.emit(self.index)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            # Set as keyframe visually
            self.set_mask_status(True)
            self.frameSelected.emit(self.index)

    def set_mask_status(self, has_mask: bool):
        self.has_mask = has_mask
        self.update_appearance()

    def update_appearance(self):
        pixmap = self.base_pixmap.copy()
        if self.has_mask:
            painter = QPainter(pixmap)
            painter.setBrush(QColor(ACCENT_COLOR))
            painter.setPen(Qt.PenStyle.NoPen)
            # Draw orange marker at the bottom
            painter.drawRect(0, self.height() - 5, self.width(), 5)
            painter.end()
        self.setPixmap(pixmap)

class Timeline(QScrollArea):
    frameRequested = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(100)
        self.setWidgetResizable(True)
        self.setStyleSheet(f"background-color: {PANEL_BG_COLOR}; border-radius: 10px; border: none;")
        self.setGraphicsEffect(create_shadow_effect())

        self.container = QWidget()
        self.layout = QHBoxLayout(self.container)
        self.layout.setContentsMargins(10, 10, 10, 10)
        self.layout.setSpacing(5)
        self.layout.setAlignment(Qt.AlignmentFlag.AlignLeft)

        self.setWidget(self.container)
        self.items = []

    def add_frame(self, index: int, frame: np.ndarray):
        item = TimelineItem(index, frame)
        item.frameSelected.connect(self.frameRequested.emit)
        self.layout.addWidget(item)
        self.items.append(item)

    def update_mask_status(self, index: int, has_mask: bool):
        if 0 <= index < len(self.items):
            self.items[index].set_mask_status(has_mask)
