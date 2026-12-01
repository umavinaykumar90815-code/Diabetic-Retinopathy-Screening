import os
import glob
import cv2
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))
from safety_engine import FundusQualityGate, FundusPreprocessor

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw", "train_images"))
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))

def batch_preprocess(target_size: int = 380):
    os.makedirs(OUT_DIR, exist_ok=True)
    gate = FundusQualityGate(blur_threshold=100.0, min_contrast=25.0)
    prep = FundusPreprocessor()

    image_paths = glob.glob(os.path.join(RAW_DIR, "*.*"))
    passed, rejected = 0, 0

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue

        status = gate.evaluate(img)
        if status["status"] == "REJECT":
            rejected += 1
            continue

        enhanced = prep.enhance_clahe(img)
        cropped = prep.crop_circular_fov(enhanced)
        resized = cv2.resize(cropped, (target_size, target_size))

        filename = os.path.basename(img_path)
        cv2.imwrite(os.path.join(OUT_DIR, filename), resized)
        passed += 1

    print(f"Batch Preprocessing Complete | Passed: {passed} | Rejected by Safety Gate: {rejected}")

if __name__ == "__main__":
    batch_preprocess()