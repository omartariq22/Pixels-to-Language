"""Differentiable reconstruction loss for RGB batches scaled to [0, 1]."""

import torch
from torch import nn
from torch.nn import functional as F


class ColorizationLoss(nn.Module):
    """Combine mean absolute error with local structural dissimilarity."""

    def __init__(self) -> None:
        super().__init__()
        # Standard 11 x 11 Gaussian SSIM window, sigma = 1.5 pixels.
        offsets = torch.arange(-5, 6, dtype=torch.float32)
        weights = torch.softmax(-0.5 * (offsets / 1.5).square(), dim=0)
        window = torch.outer(weights, weights)
        self.register_buffer("window", window.expand(3, 1, 11, 11).contiguous())

    def ssim(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Average SSIM over valid windows, RGB channels and batch items."""
        if prediction.shape != target.shape or prediction.ndim != 4 or prediction.size(1) != 3:
            raise ValueError("Expected matching RGB batches shaped [batch, 3, height, width]")
        if min(prediction.shape[-2:]) < 11:
            raise ValueError("SSIM requires images at least 11 pixels wide and high")

        # Variance subtracts similar numbers, so keep it in float32 even under AMP.
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            x, y = prediction.float(), target.float()
            moments = torch.cat((x, y, x.square(), y.square(), x * y))
            mx, my, xx, yy, xy = F.conv2d(moments, self.window, groups=3).chunk(5)
            vx = xx - mx.square()
            vy = yy - my.square()
            covariance = xy - mx * my
            c1, c2 = 0.01 ** 2, 0.03 ** 2
            brightness = (2 * mx * my + c1) / (mx.square() + my.square() + c1)
            structure = (2 * covariance + c2) / (vx + vy + c2)
            return (brightness * structure).mean()

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        similarity = self.ssim(prediction, target)
        mae = F.l1_loss(prediction.float(), target.float())
        return 0.8 * mae + 0.2 * (1 - similarity)
