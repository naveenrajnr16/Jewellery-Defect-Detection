from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    scale_up: bool = True,
) -> np.ndarray:
    """Resize with aspect-ratio preservation and padding for YOLO-style input.

    Letterboxing is preferred for YOLOv8 because it standardizes the network
    input size without stretching jewellery geometry. That matters for tiny
    defects like bent prongs and missing stones where local shape is critical.
    """

    original_height, original_width = image.shape[:2]
    target_height, target_width = new_shape

    if original_height == 0 or original_width == 0:
        raise ValueError("Cannot letterbox an empty image.")

    scale = min(target_height / original_height, target_width / original_width)
    if not scale_up:
        scale = min(scale, 1.0)

    resized_width = int(round(original_width * scale))
    resized_height = int(round(original_height * scale))

    if (resized_width, resized_height) != (original_width, original_height):
        interpolation = cv2.INTER_LINEAR if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=interpolation)
    else:
        resized = image.copy()

    pad_width = target_width - resized_width
    pad_height = target_height - resized_height

    left = pad_width // 2
    right = pad_width - left
    top = pad_height // 2
    bottom = pad_height - top

    return cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=color,
    )
