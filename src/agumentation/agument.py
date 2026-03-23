import cv2
import random

def augment_image(img):
    if random.random() > 0.5:
        img = cv2.flip(img, 1)

    angle = random.randint(-15, 15)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
    img = cv2.warpAffine(img, M, (w, h))

    alpha = 1 + random.uniform(-0.2, 0.2)
    beta = random.randint(-20, 20)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    return img