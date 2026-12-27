import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models

from classify_bears import run_model
from rnn_pollution import split_data


class Projects(unittest.TestCase):
    def test_split(self):
        july = np.arange(200, dtype=np.float32)
        mu, sigma, parts = split_data(july, july + 200)
        self.assertAlmostEqual(mu, 79.5)
        for (x, y), start, end in zip(
            parts, [0, 160, 200], [159, 199, 399], strict=True
        ):
            self.assertAlmostEqual(float(x[0, 0] * sigma + mu), start, places=4)
            self.assertAlmostEqual(float(y[-1, -1] * sigma + mu), end, places=4)
            self.assertEqual(y.shape, (end - start + 1 - 27, 4))

    def test_constant(self):
        with self.assertRaises(ValueError):
            split_data(np.ones(200), np.ones(100))

    def test_bear_metrics(self):
        class Fixture(torch.nn.Module):
            def forward(self, x):
                self_input = torch.zeros((len(x), 1000))
                self_input[:, 295] = 10
                self_input[:, 294] = 9
                return self_input

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "input.png"
            Image.new("RGB", (256, 256)).save(f)
            result = run_model(
                Fixture(), "fixture", [f], models.ResNet50_Weights.IMAGENET1K_V1
            )
            self.assertEqual(
                (result["exact"], result["bear"], result["top5"]), (0, 1, 1)
            )
