import logging
from pathlib import Path
from typing import Literal, Tuple, List, Optional
import numpy as np
import cv2

from blazemask.engine.openvino_backend import OpenVINOBackend

logger = logging.getLogger(__name__)

class SegmentationEngine:
    def __init__(self, backend: OpenVINOBackend, model_dir: Path, quality: Literal['L0', 'L1'] = 'L0'):
        self.backend = backend
        self.quality = quality

        # In a real scenario, we'd load specific encoder/decoder XML files.
        # For our mock setup, we just use a generic name.
        self.encoder_name = f"sam_encoder_{quality}"
        self.decoder_name = f"sam_decoder_{quality}"

        # Try to load models. The backend will handle fallback to mock if needed.
        self.backend.load_model(model_dir / f"{self.encoder_name}.xml", self.encoder_name)
        self.backend.load_model(model_dir / f"{self.decoder_name}.xml", self.decoder_name)

        self.current_image_embedding = None
        self.original_shape = None

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Resizes longest edge to 1024, pads, and normalizes with ImageNet means/std.
        """
        self.original_shape = image.shape[:2] # (H, W)

        # 1. Resize longest edge to 1024
        target_size = 1024
        h, w = self.original_shape
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized_image = cv2.resize(image, (new_w, new_h))

        # 2. Normalize (ImageNet means/std) - Expects BGR from video_io, convert to RGB
        img_rgb = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        normalized = (img_rgb - mean) / std

        # 3. Pad to 1024x1024
        pad_h = target_size - new_h
        pad_w = target_size - new_w
        padded = np.pad(normalized, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')

        # Transpose to NCHW
        tensor = np.transpose(padded, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0) # (1, 3, 1024, 1024)

        return tensor

    def set_image(self, image: np.ndarray):
        """
        Caches the image embedding by running the encoder.
        """
        logger.debug("Setting image and running SAM encoder...")
        input_tensor = self.preprocess_image(image)

        # Run encoder
        outputs = self.backend.infer(self.encoder_name, {"image": input_tensor})
        # Assuming the encoder returns an embedding named 'embedding'
        # In mock mode, this might just return dummy data
        self.current_image_embedding = outputs.get("embedding", np.zeros((1, 256, 64, 64), dtype=np.float32))

    def predict(self, points: List[Tuple[int, int]], labels: List[int], box: Optional[Tuple[int, int, int, int]] = None) -> Tuple[np.ndarray, float]:
        """
        Runs the decoder with points/box and returns a binary mask (original size) and confidence.
        """
        if self.current_image_embedding is None:
            raise RuntimeError("Image not set. Call set_image() first.")

        logger.debug(f"Running SAM decoder with {len(points)} points...")

        # In a real implementation, we would construct the point/box prompt tensors here
        # For the mock/wrapper, we just pass dummy prompts matching OpenVINO signature
        point_coords = np.array(points, dtype=np.float32).reshape(1, -1, 2) if points else np.zeros((1, 1, 2), dtype=np.float32)
        point_labels = np.array(labels, dtype=np.float32).reshape(1, -1) if labels else np.zeros((1, 1), dtype=np.float32)

        inputs = {
            "image_embeddings": self.current_image_embedding,
            "point_coords": point_coords,
            "point_labels": point_labels
        }

        outputs = self.backend.infer(self.decoder_name, inputs)

        # In mock mode, 'masks' and 'iou_predictions' are returned
        masks = outputs.get("masks", np.zeros((1, 1, 256, 256), dtype=np.float32))
        iou = outputs.get("iou_predictions", np.array([[0.0]], dtype=np.float32))

        # Post-process mask: resize back to original image shape and threshold
        mask_2d = masks[0, 0] # (H, W)

        if self.original_shape:
            # Upscale back to original shape
            mask_2d = cv2.resize(mask_2d, (self.original_shape[1], self.original_shape[0]), interpolation=cv2.INTER_LINEAR)

        # Threshold at 0.0 (logits)
        binary_mask = mask_2d > 0.0

        return binary_mask, float(iou[0, 0])
