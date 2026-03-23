from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk in BGR format.

    OpenCV uses BGR channel ordering, which is also what Ultralytics pipelines
    typically expect before internal tensor conversion. Keeping the image in its
    native OpenCV format avoids unnecessary copies or color conversions.
    """

    image_path = Path(path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(f"Unable to load image from '{image_path}'.")

    return image
