from PyQt6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem
from PyQt6.QtCore import Qt, pyqtSignal, QPointF
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QPen
import numpy as np

from blazemask.ui.styles import ACCENT_COLOR

class VideoCanvas(QGraphicsView):
    # Emits (x, y) relative to original image size
    pointClicked = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setStyleSheet("background-color: transparent; border: none;")

        self.image_item = QGraphicsPixmapItem()
        self.mask_item = QGraphicsPixmapItem()
        self.scene.addItem(self.image_item)
        self.scene.addItem(self.mask_item)

        self.current_scale = 1.0
        self.original_size = None

    def set_image(self, frame: np.ndarray):
        h, w, c = frame.shape
        self.original_size = (w, h)
        bytes_per_line = 3 * w
        qimg = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        self.image_item.setPixmap(QPixmap.fromImage(qimg))
        self.scene.setSceneRect(0, 0, w, h)

        # Auto-fit on first load
        if self.current_scale == 1.0:
            self.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def set_mask(self, mask: np.ndarray):
        """
        Expects a boolean mask.
        Renders it as a semi-transparent orange overlay.
        """
        if mask is None:
            self.mask_item.setPixmap(QPixmap())
            return

        h, w = mask.shape
        # Create an RGBA image
        overlay = np.zeros((h, w, 4), dtype=np.uint8)

        # Orange tint: #FF6B00 -> RGB (255, 107, 0)
        overlay[mask] = [255, 107, 0, 128] # 50% transparency

        qimg = QImage(overlay.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
        self.mask_item.setPixmap(QPixmap.fromImage(qimg))

    def wheelEvent(self, event):
        # Smooth zoom
        zoom_in_factor = 1.15
        zoom_out_factor = 1 / zoom_in_factor

        # Set Anchors
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        # Zoom
        if event.angleDelta().y() > 0:
            zoom_factor = zoom_in_factor
        else:
            zoom_factor = zoom_out_factor

        self.scale(zoom_factor, zoom_factor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            # Shift+Click to send points for SAM
            pos = self.mapToScene(event.pos())
            x, y = int(pos.x()), int(pos.y())
            if self.original_size and 0 <= x < self.original_size[0] and 0 <= y < self.original_size[1]:
                self.pointClicked.emit(x, y)
        else:
            super().mousePressEvent(event)
