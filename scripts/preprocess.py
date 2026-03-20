import cv2
import os
import numpy as np

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FOLDER = os.path.join(BASE_DIR, "raw_images")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "processed_images")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

TARGET_SIZE = 1536  # High resolution for micro defects

# 🔍 Blur detection
def is_blurry(img, threshold=50):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


# 📊 Quality check (NEW 🔥)
def check_quality(img, filename):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    print(f"🔎 {filename} → Sharpness: {sharpness:.2f}")
    return sharpness


# 🧹 Edge-preserving denoise
def denoise(img):
    return cv2.bilateralFilter(img, d=7, sigmaColor=50, sigmaSpace=50)


# 🎯 Gentle sharpening (safe)
def sharpen(img):
    gaussian = cv2.GaussianBlur(img, (0, 0), 1.5)
    return cv2.addWeighted(img, 1.3, gaussian, -0.3, 0)


# 🎨 CLAHE enhancement (better than normalize_color)
def enhance_image(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


# 📏 YOLO letterbox (perfect)
def letterbox(img, target_size):
    h, w = img.shape[:2]

    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    img = cv2.resize(img, (new_w, new_h), interpolation=interp)

    top = (target_size - new_h) // 2
    bottom = target_size - new_h - top
    left = (target_size - new_w) // 2
    right = target_size - new_w - left

    img = cv2.copyMakeBorder(
        img,
        top, bottom,
        left, right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    return img


# 🔁 MAIN PIPELINE
for file in os.listdir(INPUT_FOLDER):
    path = os.path.join(INPUT_FOLDER, file)

    img = cv2.imread(path)
    if img is None:
        print(f"❌ Invalid: {file}")
        continue

    # 🚫 Skip blurry
    if is_blurry(img):
        print(f"⚠️ Skipped blurry: {file}")
        continue

    # 🧹 Step 1: Denoise
    img = denoise(img)

    # ✨ Step 2: Enhance contrast (CLAHE)
    img = enhance_image(img)

    # 🎯 Step 3: Sharpen
    img = sharpen(img)

    # 📏 Step 4: Resize (YOLO-ready)
    img = letterbox(img, TARGET_SIZE)

    # 🔎 Step 5: Quality check
    sharpness = check_quality(img, file)

    # Optional: skip very low quality even after processing
    if sharpness < 40:
        print(f"❌ Rejected (low quality after processing): {file}")
        continue

    # 💾 Save final image (THIS goes to YOLO)
    save_path = os.path.join(OUTPUT_FOLDER, file)
    cv2.imwrite(save_path, img,[cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"✅ Final Saved: {file}")

print("🚀 FINAL: Production-grade images ready for YOLO")