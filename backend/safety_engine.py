import cv2
import numpy as np

class FundusQualityGate:
    def __init__(self, blur_threshold: float = 100.0, min_contrast: float = 25.0):
        self.blur_threshold = blur_threshold
        self.min_contrast = min_contrast

    def evaluate(self, bgr_image: np.ndarray) -> dict:
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_intensity = float(np.mean(gray))
        contrast = float(gray.std())

        metrics = {
            "sharpness": round(sharpness, 2),
            "mean_intensity": round(mean_intensity, 2),
            "contrast": round(contrast, 2)
        }

        if sharpness < self.blur_threshold:
            return {
                "status": "REJECT",
                "metrics": metrics,
                "feedback": {
                    "en": "Blurry image. Stabilize camera and ask patient to rest their chin.",
                    "hi": "छवि धुंधली है। कृपया कैमरा स्थिर करें और रोगी को ठुड्डी टिकाने को कहें।"
                }
            }

        if mean_intensity < 35.0:
            return {
                "status": "REJECT",
                "metrics": metrics,
                "feedback": {
                    "en": "Severely underexposed image. Increase LED illumination.",
                    "hi": "छवि बहुत अंधेरी है। कृपया फ्लैश या प्रकाश बढ़ाएं।"
                }
            }

        if mean_intensity > 220.0:
            return {
                "status": "REJECT",
                "metrics": metrics,
                "feedback": {
                    "en": "Corneal glare or overexposure. Adjust camera barrel angle.",
                    "hi": "अत्यधिक चमक। कैमरे का कोण थोड़ा बदलें।"
                }
            }

        return {"status": "PASS", "metrics": metrics}


class FundusPreprocessor:
    @staticmethod
    def enhance_clahe(bgr_image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        merged = cv2.merge((cl, a, b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @staticmethod
    def crop_circular_fov(bgr_image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return bgr_image
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        return bgr_image[y:y+h, x:x+w]