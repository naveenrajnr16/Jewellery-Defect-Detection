import cv2
from src.preprocessing.pipeline import preprocess_image
from src.preprocessing.loader import load_image
from src.utils.visualization import show_and_save

path = "data/raw/ring7.jpg"

original = load_image(path)
processed = preprocess_image(path)

show_and_save(original, processed, "ring7.jpg")
