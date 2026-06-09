import unittest
from pathlib import Path
import numpy as np

from blazemask.engine.openvino_backend import OpenVINOBackend
from blazemask.engine.segmentation import SegmentationEngine
from blazemask.engine.propagation import PropagationEngine
from blazemask.engine.refinement import refine

class TestEngine(unittest.TestCase):
    def setUp(self):
        # Use mock backend for tests
        self.backend = OpenVINOBackend(use_mock=True)
        self.model_dir = Path("dummy_dir")

    def test_segmentation_mock(self):
        seg = SegmentationEngine(self.backend, self.model_dir, 'L0')

        # Create dummy image
        img = np.zeros((480, 640, 3), dtype=np.uint8)

        seg.set_image(img)
        self.assertIsNotNone(seg.current_image_embedding)

        # Predict
        mask, iou = seg.predict(points=[(100, 100)], labels=[1])

        # Check shapes and types
        self.assertEqual(mask.shape, (480, 640))
        self.assertEqual(mask.dtype, bool)
        self.assertGreaterEqual(iou, 0.0)

    def test_propagation_mock(self):
        prop = PropagationEngine(self.backend, self.model_dir, 'small')

        # Dummy frames
        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(5)]
        initial_mask = np.zeros((100, 100), dtype=bool)
        initial_mask[40:60, 40:60] = True

        # Propagate forward
        masks = prop.run(frames, initial_mask, 0, forward=True)

        self.assertEqual(len(masks), 5)
        self.assertIsNotNone(masks[0])
        self.assertIsNotNone(masks[4])
        self.assertEqual(masks[4].shape, (100, 100))

    def test_refinement(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        mask = np.zeros((100, 100), dtype=bool)
        mask[40:60, 40:60] = True

        refined = refine(mask, img)
        self.assertEqual(refined.shape, (100, 100))
        self.assertEqual(refined.dtype, bool)

if __name__ == '__main__':
    unittest.main()
