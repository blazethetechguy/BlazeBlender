from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QFileDialog, QProgressBar, QMessageBox
from PyQt6.QtCore import Qt, pyqtSignal
import os

from blazemask.ui.styles import PANEL_BG_COLOR, create_shadow_effect, ACCENT_COLOR

class ExportDialog(QDialog):
    # Emits (directory_path)
    exportConfirmed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Settings")
        self.setFixedSize(400, 200)
        self.setStyleSheet(f"background-color: {PANEL_BG_COLOR}; border-radius: 10px; color: white;")

        # Remove standard dialog window borders for a custom look
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Dialog)

        layout = QVBoxLayout(self)

        # Title
        title = QLabel("Export Sequence")
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(title)

        # Directory Selection
        dir_layout = QHBoxLayout()
        self.dir_input = QLineEdit()
        self.dir_input.setPlaceholderText("Select output directory...")
        self.dir_input.setStyleSheet("background-color: #222; padding: 5px; border-radius: 3px;")
        self.btn_browse = QPushButton("Browse")
        self.btn_browse.setStyleSheet(f"background-color: {ACCENT_COLOR}; color: black; font-weight: bold;")
        self.btn_browse.clicked.connect(self.browse_dir)
        dir_layout.addWidget(self.dir_input)
        dir_layout.addWidget(self.btn_browse)
        layout.addLayout(dir_layout)

        # Progress Bar (hidden initially)
        self.progress = QProgressBar()
        self.progress.setStyleSheet(f"""
            QProgressBar {{
                border: 1px solid #333;
                border-radius: 3px;
                text-align: center;
            }}
            QProgressBar::chunk {{
                background-color: {ACCENT_COLOR};
                width: 10px;
            }}
        """)
        self.progress.hide()
        layout.addWidget(self.progress)

        # Buttons
        btn_layout = QHBoxLayout()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_export = QPushButton("Start Export")
        self.btn_export.setStyleSheet(f"background-color: {ACCENT_COLOR}; color: black; font-weight: bold;")
        self.btn_export.clicked.connect(self.confirm_export)

        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_cancel)
        btn_layout.addWidget(self.btn_export)
        layout.addLayout(btn_layout)

    def browse_dir(self):
        directory = QFileDialog.getExistingDirectory(self, "Select Export Directory")
        if directory:
            self.dir_input.setText(directory)

    def confirm_export(self):
        path = self.dir_input.text()
        if not path:
            QMessageBox.warning(self, "Error", "Please select an output directory.")
            return

        # Check if writable
        if not os.path.exists(path):
            try:
                os.makedirs(path)
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Cannot create directory:\n{e}")
                return

        if not os.access(path, os.W_OK):
            QMessageBox.warning(self, "Error", "Directory is not writable.")
            return

        self.progress.show()
        self.progress.setValue(0)
        self.btn_export.setEnabled(False)
        self.btn_browse.setEnabled(False)
        self.dir_input.setEnabled(False)

        self.exportConfirmed.emit(path)

    def update_progress(self, value: int, maximum: int):
        self.progress.setMaximum(maximum)
        self.progress.setValue(value)
        if value >= maximum:
            self.accept()
