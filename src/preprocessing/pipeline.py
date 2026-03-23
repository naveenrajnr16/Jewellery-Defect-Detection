from __future__ import annotations

from pathlib import Path
import csv

import cv2
import numpy as np

from .letterbox import letterbox
from .loader import load_image
from .quality_check import compute_quality
from src.preprocessing.quality_check import compute_quality

# -----------------------------
# CLAHE (Optional Enhancement)
# -----------------------------
def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l = clahe.apply(l)

    merged = cv2.merge((l, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


# -----------------------------
# SINGLE IMAGE PIPELINE
# -----------------------------



def preprocess_image(path, use_clahe: bool = False):
    image = load_image(path)

    if use_clahe:
        image = apply_clahe(image)

    processed = letterbox(image, new_shape=(640, 640))

    # 🔥 QUALITY SCORE
    quality_score = compute_quality(processed)

    print(f"[INFO] {Path(path).name} → Quality Score: {quality_score}")

    return processed, quality_score


# -----------------------------
# BATCH PIPELINE 🔥🔥🔥
# -----------------------------
def process_dataset(
    input_dir: str = "data/raw",
    output_dir: str = "data/processed",
    log_file: str = "logs/quality_log.csv",
    threshold: float = 50,
    use_clahe: bool = False,
):

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    log_file = Path(log_file)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # Create CSV log
    with open(log_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image Name", "Quality Score", "Status"])

        # Loop through images
        for img_path in input_dir.glob("*.*"):
            try:
                processed, score = preprocess_image(
                    img_path,
                    use_clahe=use_clahe,
                    save=True,
                    output_dir=output_dir,
                )

                status = "GOOD" if score >= threshold else "REMOVE"

                print(f"{img_path.name} → {status}")

                writer.writerow([img_path.name, score, status])

            except Exception as e:
                print(f"[ERROR] {img_path.name}: {e}")