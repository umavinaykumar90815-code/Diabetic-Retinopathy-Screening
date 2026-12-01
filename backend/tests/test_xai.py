import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import GradCAMPlusPlus


class TinyConceptModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, kernel_size=1), nn.ReLU())
        self.target_layer = self.features[-1]
        self.concept_head = nn.Linear(8, 4)
        self.severity_head = nn.Linear(4, 1)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        features = functional.adaptive_avg_pool2d(self.features(image), 1).flatten(1)
        concepts = torch.sigmoid(self.concept_head(features))
        severity = self.severity_head(concepts)
        thresholds = torch.tensor(
            [-1.5, -0.5, 0.5, 1.5], device=image.device, dtype=image.dtype
        )
        cumulative = torch.sigmoid(severity - thresholds.unsqueeze(0))
        probabilities = torch.cat(
            (
                1 - cumulative[:, :1],
                cumulative[:, :-1] - cumulative[:, 1:],
                cumulative[:, -1:],
            ),
            dim=1,
        ).clamp_min(0)
        probabilities = probabilities / probabilities.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-8)
        return {
            "probabilities": probabilities,
            "concept_probabilities": concepts,
            "severity_score": severity,
        }


class GradCAMPlusPlusTests(unittest.TestCase):
    def test_exact_higher_order_derivatives_generate_finite_heatmap(self) -> None:
        torch.manual_seed(42)
        model = TinyConceptModel().eval()
        engine = GradCAMPlusPlus(model)

        heatmap, stats = engine.generate(torch.rand(1, 3, 24, 24))

        self.assertEqual(heatmap.shape, (380, 380))
        self.assertTrue(np.isfinite(heatmap).all())
        self.assertGreater(stats["second_derivative_abs_max"], 0)
        self.assertGreater(stats["third_derivative_abs_max"], 0)
        self.assertIn("exact second/third", stats["method_note"].lower())


if __name__ == "__main__":
    unittest.main()
