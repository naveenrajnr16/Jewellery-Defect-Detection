import cv2

def normalize(img):
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)