import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.colorization import compare, predict_colorization


class ColorizationEvaluationTests(unittest.TestCase):
    @patch("src.evaluation.colorization.ColorizationModel", torch.nn.Identity)
    def test_prediction_preserves_edges_and_removes_odd_padding(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "bird.png"
            checkpoint = Path(folder) / "model.pt"
            torch.save({"model_state_dict": {}}, checkpoint)
            for width, height in [(448, 250), (250, 448), (224, 224)]:
                image = Image.new("L", (width, height), 128)
                image.paste(0, (0, 0, 32, 32))
                image.paste(255, (width - 32, height - 32, width, height))
                image.save(source)
                with Image.open(predict_colorization(source, checkpoint, folder)) as output:
                    self.assertEqual(output.size, image.size)
                    self.assertLess(output.getpixel((8, 8))[0], 5)
                    self.assertGreater(output.getpixel((width - 8, height - 8))[0], 250)
                    self.assertAlmostEqual(output.getpixel((width // 2, height // 2))[0], 128, delta=2)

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
