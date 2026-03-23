import cv2

def denoise(img):
    # Light blur only (avoid losing small defects)
    return cv2.GaussianBlur(img, (3,3), 0)