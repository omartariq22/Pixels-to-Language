"""Selected CUB encoder for colorization and captioning."""
import hashlib
from pathlib import Path

import torch

from src.models.classifier import get_model


# Pin the epoch-19 ResNet-18 export so retraining cannot silently replace it.
CHECKPOINT = Path(__file__).resolve().parents[2] / "outputs/resnet18_50/encoder.pt"
SHA256 = "55959fb2ffbcd68234e9e61fbb6b2e9c08b59aac3781865290885cd7e69fe009"


def load_shared_encoder(device="cpu", *, freeze=True):
    """Use forward_features for spatial maps or forward for pooled vectors."""
    with CHECKPOINT.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Expected the selected ResNet-18 weights at {CHECKPOINT}")
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)

    model = get_model({**saved["model_config"], "pretrained": False})
    encoder = model.get_encoder()
    encoder.load_state_dict(saved["state_dict"])
    # The original export includes the unused 200-species classifier.
    encoder.backbone.fc = torch.nn.Identity()
    encoder.requires_grad_(not freeze)
    return encoder.to(device).eval()
