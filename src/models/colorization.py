"""RGB decoder for the shared ResNet-18 spatial features."""

import torch
from torch import nn


def _upsample_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Double the spatial resolution and learn a smaller set of feature maps."""
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class ColorizationDecoder(nn.Module):
    """Map [B, 512, 7, 7] features to [B, 3, 224, 224] RGB values in [0, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            _upsample_block(512, 256),
            _upsample_block(256, 128),
            _upsample_block(128, 64),
            _upsample_block(64, 32),
            _upsample_block(32, 16),
        ])
        # ResNet-18 supplies 256, 128, 64 and 64 channels at these resolutions.
        self.skip_projections = nn.ModuleList([
            nn.Identity(), nn.Identity(), nn.Identity(), nn.Conv2d(64, 32, 1, bias=False),
        ])
        self.to_rgb = nn.Sequential(nn.Conv2d(16, 3, kernel_size=1), nn.Sigmoid())

    def forward(self, features: torch.Tensor, skips: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
        """Pass *encoder.forward_with_skips(x) to add detail at 14, 28, 56 and 112 px."""
        if skips is not None and len(skips) != len(self.skip_projections):
            raise ValueError("Expected four ResNet-18 skip maps, from coarse to fine")
        for i, block in enumerate(self.blocks):
            features = block(features)
            if skips is not None and i < len(skips):
                detail = self.skip_projections[i](skips[i])
                if detail.shape != features.shape:
                    raise ValueError(f"Skip {i} has shape {detail.shape}, expected {features.shape}")
                features = features + detail
        return self.to_rgb(features)
