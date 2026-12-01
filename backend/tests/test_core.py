import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safety_engine import FundusPreprocessor, FundusQualityGate
from simulink_capacity_model import PHCConfig, RuralCapacityTwin
from pipelines.preprocess_dataset import batch_preprocess


class FundusQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = FundusQualityGate()

    def test_textured_well_lit_capture_passes_all_checks(self) -> None:
        random = np.random.default_rng(42)
        gray = random.integers(35, 220, size=(480, 640), dtype=np.uint8)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        result = self.gate.evaluate(image)

        self.assertEqual(result["status"], "PASS")
        expected_sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        self.assertEqual(result["metrics"]["sharpness"], expected_sharpness)
        self.assertGreaterEqual(result["metrics"]["sharpness"], 100)
        self.assertGreaterEqual(result["metrics"]["contrast"], 25)
        self.assertEqual(result["failed_checks"], [])

    def test_underexposed_capture_has_bilingual_guidance(self) -> None:
        image = np.full((200, 200, 3), 20, dtype=np.uint8)

        result = self.gate.evaluate(image)

        self.assertEqual(result["status"], "REJECT")
        self.assertIn("illumination", result["failed_checks"])
        self.assertTrue(result["feedback"]["en"])
        self.assertTrue(result["feedback"]["hi"])
        self.assertTrue(result["feedback"]["te"])

    def test_circular_crop_has_requested_shape_and_black_corners(self) -> None:
        image = np.zeros((500, 600, 3), dtype=np.uint8)
        cv2.circle(image, (300, 250), 180, (90, 120, 160), thickness=-1)

        cropped = FundusPreprocessor.crop_circular_fov(image, target_size=380)

        self.assertEqual(cropped.shape, (380, 380, 3))
        self.assertEqual(int(cropped[0, 0].max()), 0)
        self.assertGreater(int(cropped[190, 190].max()), 0)

    def test_batch_preprocessor_writes_only_quality_passed_images(self) -> None:
        random = np.random.default_rng(77)
        gray = random.integers(35, 220, size=(480, 640), dtype=np.uint8)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input"
            destination = root / "output"
            source.mkdir()
            self.assertTrue(cv2.imwrite(str(source / "capture.png"), image))

            counts = batch_preprocess(source, destination)
            processed = cv2.imread(str(destination / "capture.png"))

        self.assertEqual(counts, {"passed": 1, "rejected": 0, "unreadable": 0})
        self.assertIsNotNone(processed)
        self.assertEqual(processed.shape, (380, 380, 3))


class CapacityTwinTests(unittest.TestCase):
    def test_upload_math_and_seeded_queue_are_reproducible(self) -> None:
        twin = RuralCapacityTwin(PHCConfig(total_patients=25))

        first = twin.run_simulation()
        second = twin.run_simulation()

        self.assertEqual(first, second)
        self.assertEqual(first["cloud_telemedicine_baseline"]["avg_network_upload_sec"], 56.25)
        self.assertGreater(first["edge_xai_pipeline"]["avg_local_ai_inference_sec"], 0)
        self.assertGreater(
            first["cloud_telemedicine_baseline"]["avg_total_patient_turnaround_sec"],
            first["cloud_telemedicine_baseline"]["avg_network_upload_sec"],
        )
        self.assertIn("review_budget_breaches", first["edge_xai_pipeline"])

    def test_matlab_export_is_self_contained_and_uses_same_parameters(self) -> None:
        twin = RuralCapacityTwin(PHCConfig(total_patients=12, seed=7))

        script = twin.matlab_script()

        self.assertIn("nPatients = 12;", script)
        self.assertIn("rng(7);", script)
        self.assertIn("simulateClinicianQueue", script)
        self.assertNotIn("exprnd(", script)


if __name__ == "__main__":
    unittest.main()
