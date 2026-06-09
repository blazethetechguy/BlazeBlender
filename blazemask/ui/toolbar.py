from PyQt6.QtWidgets import QWidget, QHBoxLayout, QPushButton, QGraphicsColorizeEffect
from PyQt6.QtCore import pyqtSignal, QPropertyAnimation
from PyQt6.QtGui import QIcon, QColor

from blazemask.ui.styles import ACCENT_COLOR, create_shadow_effect, PANEL_BG_COLOR

class HoverButton(QPushButton):
    def __init__(self, text: str, icon_name: str = ""):
        super().__init__(text)
        # Setup glow effect
        self.effect = QGraphicsColorizeEffect(self)
        self.effect.setColor(QColor(ACCENT_COLOR))
        self.effect.setStrength(0.0)
        self.setGraphicsEffect(self.effect)

        # Animation for hover
        self.anim = QPropertyAnimation(self.effect, b"strength")
        self.anim.setDuration(150)

        self.setStyleSheet("""
            QPushButton {
                font-weight: bold;
                border-radius: 5px;
            }
        """)

    def enterEvent(self, event):
        self.anim.setEndValue(1.0)
        self.anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.anim.setEndValue(0.0)
        self.anim.start()
        super().leaveEvent(event)

class Toolbar(QWidget):
    # Signals
    pointClicked = pyqtSignal()
    boxDrawn = pyqtSignal()
    brushStroked = pyqtSignal()
    propagateForwardRequested = pyqtSignal()
    propagateBackwardRequested = pyqtSignal()
    exportRequested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setFixedHeight(60)
        self.setStyleSheet(f"background-color: {PANEL_BG_COLOR}; border-radius: 10px;")
        self.setGraphicsEffect(create_shadow_effect())

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)

        # Create buttons
        self.btn_point = HoverButton("Point")
        self.btn_box = HoverButton("Box")
        self.btn_brush = HoverButton("Brush")
        self.btn_prop_fwd = HoverButton("Propagate Fwd")
        self.btn_prop_bwd = HoverButton("Propagate Bwd")
        self.btn_export = HoverButton("Export")

        # Connect signals
        self.btn_point.clicked.connect(self.pointClicked.emit)
        self.btn_box.clicked.connect(self.boxDrawn.emit)
        self.btn_brush.clicked.connect(self.brushStroked.emit)
        self.btn_prop_fwd.clicked.connect(self.propagateForwardRequested.emit)
        self.btn_prop_bwd.clicked.connect(self.propagateBackwardRequested.emit)
        self.btn_export.clicked.connect(self.exportRequested.emit)

        # Add to layout
        layout.addWidget(self.btn_point)
        layout.addWidget(self.btn_box)
        layout.addWidget(self.btn_brush)
        layout.addStretch()
        layout.addWidget(self.btn_prop_bwd)
        layout.addWidget(self.btn_prop_fwd)
        layout.addStretch()
        layout.addWidget(self.btn_export)
