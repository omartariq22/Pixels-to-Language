import unittest
from unittest.mock import patch

import torch

from src.models.classifier import get_model
from src.models.colorization import ColorizationModel


class ColorizationFineTuneTests(unittest.TestCase):
    @patch("src.models.colorization.load_shared_encoder")
    def test_training_modes_and_gradients(self, load_encoder):
        encoder = get_model({"model_type": "transfer", "model_name": "resnet18",
                             "num_classes": 200, "pretrained": False}).get_encoder()
        encoder.backbone.fc = torch.nn.Identity()
        load_encoder.return_value = encoder.requires_grad_(False).eval()
        frozen = ColorizationModel().train()
        self.assertFalse(any(p.requires_grad for p in frozen.encoder.parameters()))
        self.assertFalse(encoder.backbone.layer4.training)

        model = ColorizationModel(fine_tune=True)
        model.eval()
        self.assertFalse(any(m.training for m in model.modules()))
        model.train()
        net = model.encoder.backbone
        for block in (net.bn1, net.layer1, net.layer2):
            self.assertFalse(any(m.training for m in block.modules()))
        for block in (net.layer3, net.layer4, model.decoder):
            self.assertTrue(all(m.training for m in block.modules()))
        model(torch.rand(1, 3, 224, 224)).mean().backward()
        for name, parameter in model.named_parameters():
            expected = name.startswith(("encoder.backbone.layer3.", "encoder.backbone.layer4.",
                                        "decoder."))
            self.assertEqual(parameter.grad is not None, expected, name)
