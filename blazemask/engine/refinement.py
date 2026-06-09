import numpy as np
import cv2

def refine(mask: np.ndarray, image: np.ndarray) -> np.ndarray:
    """
    Applies edge refinement to the mask using OpenCV guidedFilter.

    Args:
        mask: Boolean numpy array (H, W).
        image: BGR numpy array (H, W, 3).

    Returns:
        Refined boolean numpy array (H, W).
    """
    # Convert mask to float32 [0.0, 1.0] for the guided filter
    mask_f32 = mask.astype(np.float32)

    # Guided filter needs image as float32 [0.0, 1.0] or uint8
    image_f32 = image.astype(np.float32) / 255.0

    # Parameters as per spec: radius=5, eps=1e-2
    radius = 5
    eps = 1e-2

    # guidedFilter(guide, src, radius, eps)
    refined_mask_f32 = cv2.ximgproc.guidedFilter(
        guide=image_f32,
        src=mask_f32,
        radius=radius,
        eps=eps
    )

    # Threshold back to boolean
    refined_mask = refined_mask_f32 > 0.5

    return refined_mask
