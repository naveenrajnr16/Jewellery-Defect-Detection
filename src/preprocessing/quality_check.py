import cv2
import numpy as np
def compute_quality(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = np.mean(gray)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    noise = np.std(gray)
    contrast = gray.max() - gray.min()
    h, w = gray.shape

    # 🚨 HARD FILTER
    if sharpness < 120 or contrast < 40:
        return 0

    # Brightness
    b_score = max(0, 1 - abs(brightness - 120) / 120)

    # 🔥 STRICT SHARPNESS
    if sharpness < 150:
        s_score = 0
    else:
        s_score = min(sharpness / 400, 1)

    # Noise
    n_score = max(0, 1 - noise / 50)

    # Contrast
    c_score = min(contrast / 255, 1)

    # Resolution
    r_score = 1 if w >= 640 and h >= 640 else (w*h)/(640*640)

    final = (
        0.2*b_score +
        0.4*s_score +   # 🔥 increase weight
        0.1*n_score +
        0.2*c_score +
        0.1*r_score
    ) * 100

    return round(final, 2)