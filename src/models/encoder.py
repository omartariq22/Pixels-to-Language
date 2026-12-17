"""Custom CNN encoder for bird image feature extraction."""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Halve resolution on both paths, then combine their features."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride=2, bias=False),
            nn.BatchNorm2d(outputs),
        )

    def forward(self, x):
        return torch.relu(self.main(x) + self.skip(x))


class CNNEncoder(nn.Module):
    """Five-block CNN encoder built from scratch."""

    _FEATURE_DIM: int = 512

    def __init__(self, residual=False) -> None:
        super().__init__()

        channel_sizes = [3, 64, 128, 256, 512, 512]

        blocks: list[nn.Module] = []
        for in_ch, out_ch in zip(channel_sizes[:-1], channel_sizes[1:]):
            block = ResidualBlock if residual else self._make_block
            blocks.append(block(in_ch, out_ch))

        self.features = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode an image batch into feature vectors."""
        x = self.forward_features(x)
        x = self.pool(x)
        x = self.flatten(x)
        return x

    def get_feature_dim(self) -> int:
        """Return the dimensionality of the output feature vector."""
        return self._FEATURE_DIM

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial features for Grad-CAM and future colorization."""
        return self.features(x)


    @staticmethod
    def _make_block(in_channels: int, out_channels: int) -> nn.Sequential:
        """Create a single conv block: Conv2d → BN → ReLU → MaxPool."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
