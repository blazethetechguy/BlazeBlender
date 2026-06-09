from PyQt6.QtGui import QPalette, QColor, QFontDatabase, QFont
from PyQt6.QtWidgets import QApplication, QGraphicsDropShadowEffect, QGraphicsBlurEffect
from PyQt6.QtCore import Qt

# Colors
BG_COLOR = "#080808"
PANEL_BG_COLOR = "rgba(15, 15, 15, 0.85)" # Semi-transparent for glass-morphism
ACCENT_COLOR = "#FF6B00"
TEXT_COLOR = "#FFFFFF"
TEXT_MUTED = "#888888"

def apply_dark_theme(app: QApplication):
    """
    Applies the global dark theme palette to the application.
    """
    palette = QPalette()

    # Background
    palette.setColor(QPalette.ColorRole.Window, QColor(BG_COLOR))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT_COLOR))
    palette.setColor(QPalette.ColorRole.Base, QColor(BG_COLOR))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#121212"))

    # Tooltips
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(TEXT_COLOR))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT_COLOR))

    # Text
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT_COLOR))
    palette.setColor(QPalette.ColorRole.Button, QColor("#1A1A1A"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT_COLOR))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(ACCENT_COLOR))

    # Highlights
    palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT_COLOR))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(BG_COLOR))

    app.setPalette(palette)

    # Load Inter font if available (in a real app, we'd bundle the TTF)
    # For now, we try to use the system font or a generic sans-serif
    font = QFont("Inter", 10)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    app.setFont(font)

    # Global stylesheet for specific tweaks (like removing borders)
    app.setStyleSheet(f"""
        QWidget {{
            font-family: 'Inter', sans-serif;
        }}
        QMainWindow::separator {{
            background: {ACCENT_COLOR};
            width: 1px;
            height: 1px;
        }}
        QScrollBar:horizontal {{
            border: none;
            background: #111111;
            height: 10px;
            margin: 0px 0px 0px 0px;
        }}
        QScrollBar::handle:horizontal {{
            background: {ACCENT_COLOR};
            min-width: 20px;
            border-radius: 5px;
        }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
            width: 0px;
        }}
        QPushButton {{
            background-color: transparent;
            border: none;
            color: {TEXT_COLOR};
            padding: 8px;
        }}
        QPushButton:hover {{
            color: {ACCENT_COLOR};
        }}
    """)

def create_glass_effect() -> QGraphicsBlurEffect:
    """Creates a blur effect for panels."""
    effect = QGraphicsBlurEffect()
    effect.setBlurRadius(15)
    return effect

def create_shadow_effect() -> QGraphicsDropShadowEffect:
    """Creates a soft shadow effect for panels."""
    shadow = QGraphicsDropShadowEffect()
    shadow.setBlurRadius(20)
    shadow.setColor(QColor(0, 0, 0, 150))
    shadow.setOffset(0, 4)
    return shadow
