import math
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.colorization import compare


class ColorizationEvaluationTests(unittest.TestCase):
    def test_each_image_has_equal_weight_including_partial_batch(self):
        gray = torch.ones(3, 3, 16, 16)
        gray[2] = 0.5
        loader = DataLoader(TensorDataset(gray, torch.zeros_like(gray)), batch_size=2)
        scores = compare({"half": lambda x: x / 2}, loader, torch.device("cpu"))
        baseline = scores["grayscale"]
        self.assertAlmostEqual(baseline["mae"], 2.5 / 3)
        self.assertAlmostEqual(baseline["psnr_db"], 20 * math.log10(2) / 3, places=6)
        # For constant images SSIM reduces to its brightness term.
        expected = (2 * 0.0001 / 1.0001 + 0.0001 / 0.2501) / 3
        self.assertAlmostEqual(baseline["ssim"], expected, places=6)
        self.assertAlmostEqual(scores["half"]["mae"], 1.25 / 3)
        self.assertAlmostEqual(scores["half"]["psnr_db"] - baseline["psnr_db"],
                               20 * math.log10(2), places=6)
