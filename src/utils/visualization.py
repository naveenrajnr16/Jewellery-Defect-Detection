from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def create_comparison(original: np.ndarray, processed: np.ndarray) -> np.ndarray:
    """Build a side-by-side comparison image for qualitative review."""

    original_resized = cv2.resize(
        original,
        (processed.shape[1], processed.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    return cv2.hconcat([original_resized, processed])


def save_comparison(original: np.ndarray, processed: np.ndarray, output_path: str | Path) -> Path:
    """Save a before/after comparison image to disk."""

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    comparison = create_comparison(original, processed)
    cv2.imwrite(str(output_file), comparison)
    return output_file


def show_and_save(original: np.ndarray, processed: np.ndarray, name: str) -> Path:
    """Display and persist a before/after visualization for manual inspection."""

    comparison = create_comparison(original, processed)

    cv2.imshow("Before vs After", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    output_path = Path("outputs") / "before_after" / name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), comparison)
    return output_path
