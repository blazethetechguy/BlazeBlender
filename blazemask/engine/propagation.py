import logging
from pathlib import Path
from typing import List, Tuple
import numpy as np
import cv2

from blazemask.engine.openvino_backend import OpenVINOBackend

logger = logging.getLogger(__name__)

class PropagationEngine:
    def __init__(self, backend: OpenVINOBackend, model_dir: Path, variant: str = 'small'):
        self.backend = backend
        self.variant = variant
        self.model_name = f"cutie_{variant}"

        # Load the Cutie model
        self.backend.load_model(model_dir / f"{self.model_name}.xml", self.model_name)

    def preprocess_frame(self, image: np.ndarray) -> np.ndarray:
        """
        Prepares a frame for Cutie (resize, normalize).
        """
        # Simplistic preprocessing for the mock wrapper
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Cutie typical size might be 480p, adjust as needed
        img_resized = cv2.resize(img_rgb, (854, 480))
        tensor = np.transpose(img_resized, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0) # (1, 3, 480, 854)
        return tensor

    def run(self, frames: List[np.ndarray], initial_mask: np.ndarray, start_idx: int, forward: bool = True) -> List[np.ndarray]:
        """
        Propagates the mask through the list of frames.
        Returns a list of boolean masks.
        """
        logger.info(f"Running propagation (forward={forward}) from index {start_idx}...")

        result_masks = [None] * len(frames)
        result_masks[start_idx] = initial_mask

        # Cutie utilizes a memory bank. We'd initialize it here.
        # For the engine wrapper, we simulate the loop.

        direction = 1 if forward else -1
        current_idx = start_idx + direction

        # We need the original mask resized to Cutie's internal size if needed
        # but for simplicity, we'll just mock the iteration

        while 0 <= current_idx < len(frames):
            frame_tensor = self.preprocess_frame(frames[current_idx])

            # Real implementation would pass memory bank states
            inputs = {"image": frame_tensor}
            outputs = self.backend.infer(self.model_name, inputs)

            # Extract mock mask
            pred_mask = outputs.get("mask", np.zeros((1, 1, 480, 854), dtype=np.float32))[0, 0]

            # Resize back to frame size
            original_h, original_w = frames[current_idx].shape[:2]
            pred_mask_resized = cv2.resize(pred_mask, (original_w, original_h))

            binary_mask = pred_mask_resized > 0.0
            result_masks[current_idx] = binary_mask

            current_idx += direction

        return result_masks
