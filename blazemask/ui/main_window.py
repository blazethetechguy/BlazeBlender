import logging
from pathlib import Path
import time
from typing import List, Optional

import numpy as np
from PyQt6.QtWidgets import QMainWindow, QVBoxLayout, QWidget, QStatusBar, QLabel, QMessageBox, QApplication
from PyQt6.QtCore import Qt, QThread, pyqtSignal

from blazemask.engine.openvino_backend import OpenVINOBackend
from blazemask.engine.video_io import VideoIO
from blazemask.engine.segmentation import SegmentationEngine
from blazemask.engine.propagation import PropagationEngine
from blazemask.engine.refinement import refine
from blazemask.ui.toolbar import Toolbar
from blazemask.ui.timeline import Timeline
from blazemask.ui.video_canvas import VideoCanvas
from blazemask.ui.export_dialog import ExportDialog
from blazemask.ui.styles import apply_dark_theme

logger = logging.getLogger(__name__)

class VideoLoaderThread(QThread):
    framesLoaded = pyqtSignal(list)
    errorOccurred = pyqtSignal(str)

    def __init__(self, video_path: Path):
        super().__init__()
        self.video_path = video_path

    def run(self):
        try:
            io = VideoIO()
            frames = list(io.open_video(self.video_path))
            self.framesLoaded.emit(frames)
        except Exception as e:
            self.errorOccurred.emit(str(e))

class ExporterThread(QThread):
    progressUpdated = pyqtSignal(int, int)
    finished = pyqtSignal()

    def __init__(self, frames: List[np.ndarray], masks: List[Optional[np.ndarray]], out_dir: Path):
        super().__init__()
        self.frames = frames
        self.masks = masks
        self.out_dir = out_dir

    def run(self):
        io = VideoIO()
        total = len(self.frames)

        # Composite frames with masks into PNG sequence
        composited_frames = []
        for i, (frame, mask) in enumerate(zip(self.frames, self.masks)):
            if mask is not None:
                # Apply mask to alpha channel
                # Frame is BGR, we need BGRA
                import cv2
                bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
                # Where mask is false, set alpha to 0
                bgra[~mask, 3] = 0
                composited_frames.append(bgra)
            else:
                # No mask, keep original (or empty, depending on spec)
                # Usually we want the whole frame or completely empty
                composited_frames.append(frame)

            self.progressUpdated.emit(i + 1, total)

        io.write_video(composited_frames, self.out_dir)
        self.finished.emit()

class MainWindow(QMainWindow):
    def __init__(self, video_path: Optional[Path] = None):
        super().__init__()
        self.setWindowTitle("BlazeMask")
        self.resize(1280, 720)

        # Core State
        self.frames: List[np.ndarray] = []
        self.masks: List[Optional[np.ndarray]] = []
        self.current_frame_idx = 0
        self.video_path = video_path

        # Initialize UI Components
        self._setup_ui()

        # Initialize Engine
        self._init_engine()

        if self.video_path:
            self.load_video(self.video_path)

    def _setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Toolbar
        self.toolbar = Toolbar()
        self.toolbar.pointClicked.connect(self.on_tool_point)
        self.toolbar.propagateForwardRequested.connect(lambda: self.on_propagate(forward=True))
        self.toolbar.propagateBackwardRequested.connect(lambda: self.on_propagate(forward=False))
        self.toolbar.exportRequested.connect(self.on_export_requested)
        layout.addWidget(self.toolbar)

        # Video Canvas
        self.canvas = VideoCanvas()
        self.canvas.pointClicked.connect(self.on_canvas_clicked)
        layout.addWidget(self.canvas, stretch=1)

        # Timeline
        self.timeline = Timeline()
        self.timeline.frameRequested.connect(self.set_current_frame)
        layout.addWidget(self.timeline)

        # Status Bar
        self.status_bar = QStatusBar()
        self.fps_label = QLabel("FPS: -- | Latency: -- ms")
        self.status_bar.addPermanentWidget(self.fps_label)
        self.setStatusBar(self.status_bar)

    def _init_engine(self):
        try:
            self.backend = OpenVINOBackend()
            model_dir = Path("blazemask/models")

            # Using try-except and fallback logic handled mostly in backend
            self.segmentation = SegmentationEngine(self.backend, model_dir / "sam_L0", quality='L0')
            self.propagation = PropagationEngine(self.backend, model_dir / "cutie_small", variant='small')

            logger.info("Engine initialized.")
        except Exception as e:
            logger.error(f"Failed to initialize engine: {e}. Falling back to mock implementation completely.")
            QMessageBox.warning(self, "Engine Error", f"Failed to load OpenVINO engine: {e}\nFalling back to mock mode.")
            self.backend = OpenVINOBackend(use_mock=True)
            self.segmentation = SegmentationEngine(self.backend, model_dir / "sam_L0", quality='L0')
            self.propagation = PropagationEngine(self.backend, model_dir / "cutie_small", variant='small')

    def load_video(self, path: Path):
        self.status_bar.showMessage("Loading video...")
        self.loader_thread = VideoLoaderThread(path)
        self.loader_thread.framesLoaded.connect(self.on_video_loaded)
        self.loader_thread.errorOccurred.connect(self.on_video_error)
        self.loader_thread.start()

    def on_video_loaded(self, frames: List[np.ndarray]):
        self.frames = frames
        self.masks = [None] * len(frames)

        # Populate timeline
        for i, frame in enumerate(self.frames):
            # Sample every Nth frame for timeline thumbnail to save memory if needed,
            # but for short clips we just load them all.
            self.timeline.add_frame(i, frame)

        self.set_current_frame(0)
        self.status_bar.showMessage(f"Video loaded: {len(frames)} frames", 3000)

    def on_video_error(self, err: str):
        QMessageBox.critical(self, "Error Loading Video", err)
        self.status_bar.showMessage("Error loading video.")

    def set_current_frame(self, index: int):
        if 0 <= index < len(self.frames):
            self.current_frame_idx = index
            frame = self.frames[index]
            self.canvas.set_image(frame)

            mask = self.masks[index]
            self.canvas.set_mask(mask)

            # Pre-compute image embedding if not already done for SAM
            # Real app might do this async
            t0 = time.time()
            self.segmentation.set_image(frame)
            latency = (time.time() - t0) * 1000
            self.status_bar.showMessage(f"Frame {index} ready. Embedding cached in {latency:.1f} ms")

    def on_tool_point(self):
        self.status_bar.showMessage("Ctrl+Click on the canvas to select an object.")

    def on_canvas_clicked(self, x: int, y: int):
        if not self.frames: return

        t0 = time.time()

        try:
            # Add positive point
            points = [(x, y)]
            labels = [1]

            mask, iou = self.segmentation.predict(points, labels)

            # Refine mask
            mask = refine(mask, self.frames[self.current_frame_idx])

            self.masks[self.current_frame_idx] = mask
            self.canvas.set_mask(mask)
            self.timeline.update_mask_status(self.current_frame_idx, True)

            latency = (time.time() - t0) * 1000
            fps = 1000.0 / latency if latency > 0 else 0

            self.fps_label.setText(f"FPS: {fps:.1f} | Latency: {latency:.1f} ms")
            self.status_bar.showMessage(f"Segmentation complete (IoU: {iou:.2f})")

        except Exception as e:
            logger.error(f"Segmentation failed: {e}")
            self.status_bar.showMessage("Segmentation failed.")

    def on_propagate(self, forward: bool):
        if not self.frames or self.masks[self.current_frame_idx] is None:
            QMessageBox.warning(self, "No Mask", "Please segment an object on the current frame first.")
            return

        initial_mask = self.masks[self.current_frame_idx]

        # Propagate
        t0 = time.time()

        # This will block the UI in this simple version, in reality use a QThread
        try:
            result_masks = self.propagation.run(self.frames, initial_mask, self.current_frame_idx, forward)

            # Merge results
            for i, mask in enumerate(result_masks):
                if mask is not None:
                    # Refine propagated mask
                    refined_mask = refine(mask, self.frames[i])
                    self.masks[i] = refined_mask
                    self.timeline.update_mask_status(i, True)

            total_time = (time.time() - t0) * 1000
            frames_processed = len([m for m in result_masks if m is not None]) - 1
            avg_latency = total_time / frames_processed if frames_processed > 0 else 0
            fps = 1000.0 / avg_latency if avg_latency > 0 else 0

            self.fps_label.setText(f"Prop FPS: {fps:.1f} | Avg Latency: {avg_latency:.1f} ms")
            self.status_bar.showMessage(f"Propagation complete ({frames_processed} frames).")

            # Update canvas if we moved
            self.set_current_frame(self.current_frame_idx)

        except Exception as e:
            logger.error(f"Propagation failed: {e}")
            self.status_bar.showMessage("Propagation failed.")

    def on_export_requested(self):
        if not self.frames:
            return

        dialog = ExportDialog(self)
        dialog.exportConfirmed.connect(lambda path: self.start_export(Path(path), dialog))
        dialog.exec()

    def start_export(self, path: Path, dialog: ExportDialog):
        self.exporter = ExporterThread(self.frames, self.masks, path)
        self.exporter.progressUpdated.connect(dialog.update_progress)
        self.exporter.finished.connect(lambda: self.status_bar.showMessage("Export complete!"))
        self.exporter.start()
