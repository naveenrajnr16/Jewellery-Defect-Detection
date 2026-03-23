from __future__ import annotations

from pathlib import Path
import csv
import cv2
import shutil

from src.preprocessing.loader import load_image
from src.preprocessing.pipeline import preprocess_image
from src.utils.grid_visualization import create_grid_comparison
from src.utils.visualization import save_comparison


# -----------------------------
# 📁 PATHS
# -----------------------------
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REJECTED_DIR = Path("data/rejected")   # 🔥 NEW
COMPARISON_DIR = Path("outputs/before_after")
LOG_FILE = Path("logs/quality_log.csv")

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# -----------------------------
# 🚀 MAIN PIPELINE
# -----------------------------
def process_dataset(
    use_clahe: bool = False,
    create_grid: bool = True,
    pair_columns: int = 1,
    threshold: float = 75,
):
    # Create folders
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    REJECTED_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Create CSV log
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image Name", "Quality Score", "Status"])

        for image_path in sorted(RAW_DIR.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue

            try:
                # Load original image
                original = load_image(image_path)

                # 🔥 Preprocess + Quality Score
                processed, score = preprocess_image(image_path, use_clahe=use_clahe)

                # -----------------------------
                # 🎯 DECISION LOGIC
                # -----------------------------
                if score < threshold:
                    status = "REMOVED"

                    # Move bad image to rejected/
                    rejected_path = REJECTED_DIR / image_path.name
                    shutil.move(str(image_path), str(rejected_path))

                    print(f"{image_path.name} ❌ MOVED TO rejected/")

                else:
                    status = "GOOD"

                    # Save good image
                    processed_output_path = PROCESSED_DIR / image_path.name
                    cv2.imwrite(str(processed_output_path), processed)

                    print(f"{image_path.name} ✅ GOOD")

                # -----------------------------
                # 🖼️ SAVE COMPARISON
                # -----------------------------
                comparison_output_path = COMPARISON_DIR / image_path.name
                save_comparison(original, processed, comparison_output_path)

                # -----------------------------
                # 📊 LOG CSV
                # -----------------------------
                writer.writerow([image_path.name, score, status])

            except Exception as e:
                print(f"[ERROR] {image_path.name}: {e}")

    # -----------------------------
    # 📊 GRID VISUALIZATION
    # -----------------------------
    if create_grid:
        grid_path = create_grid_comparison(
            raw_dir=RAW_DIR,
            processed_dir=PROCESSED_DIR,
            output_path=COMPARISON_DIR / "grid_comparison.png",
            image_size=(640, 640),
            pair_columns=pair_columns,
            show=False,
        )

        if grid_path:
            print(f"Saved grid comparison → {grid_path}")
        else:
            print("Grid skipped (no matching images)")


# -----------------------------
# ▶️ RUN
# -----------------------------
if __name__ == "__main__":
    process_dataset(use_clahe=False, create_grid=True)