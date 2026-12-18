"""Classification heads for the scratch CNN and torchvision backbones."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torchvision.models as tv_models

from src.models.encoder import CNNEncoder


class BirdClassifier(nn.Module):
    """Classification head on top of an arbitrary feature encoder."""

    def __init__(self, encoder: nn.Module, num_classes: int = 200, dropout: float = 0.5) -> None:
        super().__init__()

        if not hasattr(encoder, "get_feature_dim"):
            raise TypeError(
                "encoder must implement get_feature_dim() -> int. "
                f"Got {type(encoder).__name__}."
            )

        self.encoder = encoder
        feature_dim: int = encoder.get_feature_dim()

        self.head = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(min(dropout, 0.3)),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return classification logits of shape ``(B, num_classes)``."""
        features = self.encoder(x)
        return self.head(features)

    def get_encoder(self) -> nn.Module:
        """Return the wrapped encoder (useful for downstream reuse)."""
        return self.encoder


# Mapping from architecture family → (weights enum, attribute that holds
# the final classification layer, and how to extract feature dim).

_BACKBONE_REGISTRY: dict[str, dict[str, Any]] = {
    "resnet18": {
        "factory": tv_models.resnet18,
        "weights": tv_models.ResNet18_Weights.DEFAULT,
        "head_attr": "fc",
    },
    "resnet50": {
        "factory": tv_models.resnet50,
        "weights": tv_models.ResNet50_Weights.DEFAULT,
        "head_attr": "fc",
    },
    "efficientnet_b0": {
        "factory": tv_models.efficientnet_b0,
        "weights": tv_models.EfficientNet_B0_Weights.DEFAULT,
        "head_attr": "classifier",
    },
}


class TransferLearningClassifier(nn.Module):
    """Pretrained torchvision backbone with a replaced classification head."""

    def __init__(
        self,
        model_name: str = "resnet18",
        num_classes: int = 200,
        freeze_backbone: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        if model_name not in _BACKBONE_REGISTRY:
            raise ValueError(
                f"Unsupported model_name '{model_name}'. "
                f"Choose from {list(_BACKBONE_REGISTRY.keys())}."
            )

        meta = _BACKBONE_REGISTRY[model_name]
        self.backbone: nn.Module = meta["factory"](weights=meta["weights"] if pretrained else None)
        self._head_attr: str = meta["head_attr"]
        self._model_name: str = model_name

        # Determine feature dim from the original head, then replace it.
        self._feature_dim = self._get_original_feature_dim()
        self._replace_head(num_classes)

        if freeze_backbone:
            self._freeze_backbone()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return classification logits of shape ``(B, num_classes)``."""
        return self.backbone(x)

    def get_feature_dim(self) -> int:
        """Dimensionality of the feature vector *before* the final layer."""
        return self._feature_dim

    def get_encoder(self) -> nn.Module:
        """Return the backbone *without* the classification head."""
        return _BackboneEncoder(self.backbone, self._head_attr, self._feature_dim)


    def _get_original_feature_dim(self) -> int:
        """Inspect the original head to discover ``in_features``."""
        head = getattr(self.backbone, self._head_attr)

        # ResNet: head is a plain nn.Linear
        if isinstance(head, nn.Linear):
            return head.in_features

        # EfficientNet / VGG: head is nn.Sequential; find last Linear
        if isinstance(head, nn.Sequential):
            for layer in reversed(list(head.children())):
                if isinstance(layer, nn.Linear):
                    return layer.in_features
            raise RuntimeError(
                f"Could not find nn.Linear inside {self._head_attr} "
                f"of {self._model_name}."
            )

        raise RuntimeError(
            f"Unrecognised head type {type(head)} for {self._model_name}."
        )

    def _replace_head(self, num_classes: int) -> None:
        """Replace the pretrained classification head."""
        head = getattr(self.backbone, self._head_attr)

        if isinstance(head, nn.Linear):
            # ResNet family
            setattr(
                self.backbone,
                self._head_attr,
                nn.Linear(self._feature_dim, num_classes),
            )
        elif isinstance(head, nn.Sequential):
            # EfficientNet / VGG family — rebuild the sequential with the
            # same structure but change the last Linear's out_features.
            new_layers: list[nn.Module] = []
            children = list(head.children())
            for layer in children[:-1]:
                new_layers.append(layer)
            # Last layer is always nn.Linear
            new_layers.append(nn.Linear(self._feature_dim, num_classes))
            setattr(
                self.backbone,
                self._head_attr,
                nn.Sequential(*new_layers),
            )
        else:
            raise RuntimeError(
                f"Cannot replace head of type {type(head)} "
                f"for {self._model_name}."
            )

    def _freeze_backbone(self) -> None:
        """Freeze every parameter except the new classification head."""
        # First freeze everything …
        for param in self.backbone.parameters():
            param.requires_grad = False

        # … then unfreeze the head.
        head = getattr(self.backbone, self._head_attr)
        for param in head.parameters():
            param.requires_grad = True


class _BackboneEncoder(nn.Module):
    """Thin wrapper that runs a torchvision backbone *without* its head."""

    def __init__(
        self,
        backbone: nn.Module,
        head_attr: str,
        feature_dim: int,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self._head_attr = head_attr
        self._feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward through all layers except the classification head."""
        x = self.forward_features(x)
        return torch.flatten(self.backbone.avgpool(x), 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Expose spatial features without mutating the classifier."""
        if self._head_attr == "fc":
            return self.forward_with_skips(x)[0]
        return self.backbone.features(x)

    def forward_with_skips(self, x: torch.Tensor):
        """Return ResNet features plus skip maps ordered from coarse to fine."""
        if self._head_attr != "fc":
            raise ValueError("Colorization skip features require a ResNet backbone")
        net = self.backbone
        stem = net.relu(net.bn1(net.conv1(x)))
        stage1 = net.layer1(net.maxpool(stem))
        stage2 = net.layer2(stage1)
        stage3 = net.layer3(stage2)
        return net.layer4(stage3), (stage3, stage2, stage1, stem)

    def get_feature_dim(self) -> int:
        """Dimensionality of the output feature vector."""
        return self._feature_dim


def get_model(config: dict[str, Any]) -> nn.Module:
    """Instantiate a classification model from a configuration dict."""
    model_type: str = config.get("model_type", "scratch")
    num_classes: int = config.get("num_classes", 200)

    if model_type == "scratch":
        encoder = CNNEncoder(residual=config.get("residual", False))
        return BirdClassifier(encoder=encoder, num_classes=num_classes, dropout=config.get("dropout", 0.5))

    if model_type == "transfer":
        model_name: str = config.get("model_name", "resnet18")
        freeze_backbone: bool = config.get("freeze_backbone", False)
        return TransferLearningClassifier(
            model_name=model_name,
            num_classes=num_classes,
            freeze_backbone=freeze_backbone,
            pretrained=config.get("pretrained", True),
        )

    raise ValueError(
        f"Unknown model_type '{model_type}'. Use 'scratch' or 'transfer'."
    )
