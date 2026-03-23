from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np


SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _read_and_prepare_image(image_path: Path, image_size: tuple[int, int]) -> np.ndarray | None:
    """Read an image with OpenCV and convert it into an RGB preview tile."""

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None

    resized = cv2.resize(image, image_size, interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def _pair_image_paths(raw_dir: Path, processed_dir: Path) -> list[tuple[Path, Path | None]]:
    """Match raw files with processed files by filename."""

    raw_images = sorted(
        path for path in raw_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    processed_lookup = {
        path.name: path
        for path in processed_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    }

    return [(raw_path, processed_lookup.get(raw_path.name)) for raw_path in raw_images]


def _iter_axes(axes: np.ndarray | Iterable[plt.Axes]) -> Iterable[plt.Axes]:
    """Yield axes uniformly whether matplotlib returns a scalar or array."""

    if isinstance(axes, np.ndarray):
        return axes.flat
    return (axes,)


def create_grid_comparison(
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
    output_path: str | Path = "outputs/before_after/grid_comparison.png",
    image_size: tuple[int, int] = (640, 640),
    pair_columns: int = 1,
    dpi: int = 150,
    show: bool = False,
) -> Path | None:
    """Create and save a grid of original vs processed image comparisons.

    Each image pair occupies one logical slot:
    left cell = original image
    right cell = processed image

    `pair_columns` controls how many image pairs appear per row in the figure.
    For example:
    - `pair_columns=1` gives one image pair per row.
    - `pair_columns=2` gives two image pairs per row.
    """

    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)
    save_path = Path(output_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists() or not processed_path.exists():
        return None

    image_pairs = _pair_image_paths(raw_path, processed_path)
    if not image_pairs:
        return None

    pair_columns = max(1, pair_columns)
    total_pairs = len(image_pairs)
    rows = ceil(total_pairs / pair_columns)
    cols = pair_columns * 2

    fig_width = cols * 4.2
    fig_height = rows * 4.6
    figure, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height), dpi=dpi)
    axes_list = list(_iter_axes(axes))

    for axis in axes_list:
        axis.axis("off")

    for index, (raw_image_path, processed_image_path) in enumerate(image_pairs):
        row = index // pair_columns
        pair_offset = index % pair_columns

        original_axis = axes_list[row * cols + pair_offset * 2]
        processed_axis = axes_list[row * cols + pair_offset * 2 + 1]

        original_image = _read_and_prepare_image(raw_image_path, image_size)
        if original_image is not None:
            original_axis.imshow(original_image)
        else:
            original_axis.text(0.5, 0.5, "Failed to load", ha="center", va="center", fontsize=11, color="crimson")

        original_axis.set_title("Original", fontsize=12, fontweight="bold")
        original_axis.set_xlabel(raw_image_path.name, fontsize=10, labelpad=8)

        if processed_image_path is not None:
            processed_image = _read_and_prepare_image(processed_image_path, image_size)
            if processed_image is not None:
                processed_axis.imshow(processed_image)
            else:
                processed_axis.text(0.5, 0.5, "Failed to load", ha="center", va="center", fontsize=11, color="crimson")
        else:
            processed_axis.text(
                0.5,
                0.5,
                "Processed image\nnot found",
                ha="center",
                va="center",
                fontsize=11,
                color="dimgray",
            )

        processed_axis.set_title("Processed", fontsize=12, fontweight="bold")
        processed_axis.set_xlabel(raw_image_path.name, fontsize=10, labelpad=8)

    figure.suptitle(
        f"Original vs Processed Image Comparison\nTotal images: {total_pairs}",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97), w_pad=1.8, h_pad=2.0)
    figure.savefig(save_path, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(figure)
    return save_path
