import unittest

import torch
from skimage.color import rgb2lab

from src.evaluation.benchmark_colorization import LabColorizer, lightness


class NeutralNetwork(torch.nn.Module):
    def forward(self, luminance):
        return torch.zeros_like(luminance).expand(-1, 2, -1, -1)


class ColorizationBenchmarkTests(unittest.TestCase):
    def test_grayscale_lightness_matches_lab(self):
        gray = torch.linspace(0, 1, 256).reshape(1, 1, 16, 16).expand(-1, 3, -1, -1)
        expected = rgb2lab(gray.movedim(1, -1).numpy())[..., 0]
        torch.testing.assert_close(lightness(gray)[:, 0], torch.from_numpy(expected),
                                   rtol=0, atol=0.0001)

    def test_no_chroma_preserves_input_at_original_size(self):
        gray = torch.rand(2, 1, 32, 32).expand(-1, 3, -1, -1)
        restored = LabColorizer(NeutralNetwork())(gray)
        torch.testing.assert_close(restored, gray, rtol=0, atol=0.0002)
