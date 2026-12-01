from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class FundusQualityGate:
    def __init__(
        self,
        blur_threshold: float = 100.0,
        illumination_range: tuple[float, float] = (35.0, 220.0),
        min_contrast: float = 25.0,
    ) -> None:
        if blur_threshold < 0 or min_contrast < 0:
            raise ValueError("Quality thresholds cannot be negative.")
        if illumination_range[0] >= illumination_range[1]:
            raise ValueError("The illumination range must be increasing.")
        self.blur_threshold = blur_threshold
        self.illumination_range = illumination_range
        self.min_contrast = min_contrast

    def evaluate(self, bgr_image: np.ndarray) -> dict[str, Any]:
        if (
            not isinstance(bgr_image, np.ndarray)
            or bgr_image.ndim != 3
            or bgr_image.shape[2] != 3
            or bgr_image.size == 0
        ):
            raise ValueError("Expected a non-empty BGR image with three channels.")

        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_intensity = float(np.mean(gray))
        contrast = float(np.std(gray))

        metrics = {
            "sharpness": sharpness,
            "mean_intensity": mean_intensity,
            "contrast": contrast,
            "thresholds": {
                "minimum_sharpness": self.blur_threshold,
                "illumination_range": list(self.illumination_range),
                "minimum_contrast": self.min_contrast,
            },
        }

        failures: list[str] = []
        if sharpness < self.blur_threshold:
            failures.append("blur")
        if not self.illumination_range[0] <= mean_intensity <= self.illumination_range[1]:
            failures.append("illumination")
        if contrast < self.min_contrast:
            failures.append("contrast")

        guidance = {
            "blur": {
                "en": "Image is out of focus. Stabilize the camera and ask the patient to rest their chin.",
                "hi": "छवि स्पष्ट नहीं है। कैमरे को स्थिर करें और रोगी को ठुड्डी टिकाने को कहें।",
                "te": "చిత్రం స్పష్టంగా లేదు. కెమెరాను స్థిరంగా ఉంచి, రోగిని గడ్డం ఆనించమని చెప్పండి.",
            },
            "illumination": {
                "en": "Image illumination is outside the acceptable range. Adjust the camera light and recapture.",
                "hi": "छवि की रोशनी सही सीमा में नहीं है। कैमरे की रोशनी ठीक करके दोबारा तस्वीर लें।",
                "te": "చిత్రంలో వెలుతురు సరైన స్థాయిలో లేదు. కెమెరా వెలుతురును సర్దుబాటు చేసి మళ్లీ చిత్రీకరించండి.",
            },
            "contrast": {
                "en": "Image contrast is too low. Re-centre the camera on the retina and recapture.",
                "hi": "छवि का कंट्रास्ट बहुत कम है। कैमरे को रेटिना के बीच में रखकर दोबारा तस्वीर लें।",
                "te": "చిత్ర కాంట్రాస్ట్ చాలా తక్కువగా ఉంది. రెటీనా మధ్యలో కెమెరాను ఉంచి మళ్లీ చిత్రీకరించండి.",
            },
        }
        feedback = {
            language: " ".join(guidance[failure][language] for failure in failures)
            for language in ("en", "hi", "te")
        }
        return {
            "status": "REJECT" if failures else "PASS",
            "metrics": metrics,
            "failed_checks": failures,
            "feedback": feedback if failures else {},
        }


class FundusPreprocessor:
    @staticmethod
    def enhance_clahe(bgr_image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = cv2.merge((clahe.apply(lightness), channel_a, channel_b))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    @staticmethod
    def crop_circular_fov(bgr_image: np.ndarray, target_size: int = 380) -> np.ndarray:
        if target_size <= 0:
            raise ValueError("target_size must be greater than zero.")
        if (
            not isinstance(bgr_image, np.ndarray)
            or bgr_image.ndim != 3
            or bgr_image.shape[2] != 3
            or bgr_image.size == 0
        ):
            raise ValueError("Expected a non-empty BGR image with three channels.")

        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        _, threshold = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        height, width = gray.shape
        if contours:
            x, y, box_width, box_height = cv2.boundingRect(
                max(contours, key=cv2.contourArea)
            )
            side = min(max(box_width, box_height), max(height, width))
            center_x = x + box_width // 2
            center_y = y + box_height // 2
        else:
            side = min(height, width)
            center_x, center_y = width // 2, height // 2

        left = center_x - side // 2
        top = center_y - side // 2
        right, bottom = left + side, top + side
        pad_left, pad_top = max(0, -left), max(0, -top)
        pad_right, pad_bottom = max(0, right - width), max(0, bottom - height)
        if any((pad_left, pad_top, pad_right, pad_bottom)):
            bgr_image = cv2.copyMakeBorder(
                bgr_image,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
            left += pad_left
            top += pad_top

        crop = bgr_image[top : top + side, left : left + side]
        if crop.size == 0:
            raise ValueError("Could not locate a usable field of view.")
        crop = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)
        circle = np.zeros((target_size, target_size), dtype=np.uint8)
        cv2.circle(
            circle,
            (target_size // 2, target_size // 2),
            target_size // 2,
            255,
            thickness=-1,
        )
        return cv2.bitwise_and(crop, crop, mask=circle)
