import unittest

import torch

from src.training.colorization_loss import ColorizationLoss


class ColorizationLossTests(unittest.TestCase):
    def test_identity_and_black_white_contrast(self):
        loss = ColorizationLoss()
        image = torch.rand(2, 3, 24, 24)
        self.assertAlmostEqual(loss(image, image).item(), 0.0, places=6)
        # For constant black and white, the SSIM structure term is one.
        expected = 0.8 + 0.2 * (1 - 0.0001 / 1.0001)
        self.assertAlmostEqual(loss(torch.zeros_like(image), torch.ones_like(image)).item(),
                               expected, places=5)

    def test_structure_and_gradients(self):
        loss = ColorizationLoss()
        stripes = torch.zeros(1, 3, 32, 32)
        stripes[:, :, ::2, :] = 1
        prediction = (1 - stripes).requires_grad_()
        similarity = loss.ssim(prediction, stripes)
        self.assertLess(similarity.item(), 0)
        similarity.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertGreater(prediction.grad.abs().sum().item(), 0)
