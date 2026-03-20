import cv2
import os

input_folder = "../dataset/raw"
output_folder = "../dataset/processed"

os.makedirs(output_folder, exist_ok=True)

TARGET_SIZE = 1536  # 🔥 Increase this (not 640)

#1024, 1280, even 1536 (if GPU allows)

def preprocess_for_yolo(image_path):
    img = cv2.imread(image_path)

    if img is None:
        print(f"Skipping: {image_path}")
        return None

    h, w = img.shape[:2]

    # Scale to larger size (preserve detail)
    scale = TARGET_SIZE / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Padding
    top = (TARGET_SIZE - new_h) // 2
    bottom = TARGET_SIZE - new_h - top
    left = (TARGET_SIZE - new_w) // 2
    right = TARGET_SIZE - new_w - left

    img = cv2.copyMakeBorder(
        img, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=[114,114,114]
    )

    return img


for file in os.listdir(input_folder):
    path = os.path.join(input_folder, file)

    processed = preprocess_for_yolo(path)

    if processed is not None:
        save_path = os.path.join(output_folder, file)
        cv2.imwrite(save_path, processed)

print("High-resolution preprocessing done ✅")