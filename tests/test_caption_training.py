import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.data.captions import build_vocabulary
from src.models.captioning import CaptionModel
from src.training.captioning import run_epoch


class CaptionTrainingTests(unittest.TestCase):
    @patch("src.models.captioning.load_shared_encoder")
    def test_epoch_weights_tokens_and_only_updates_decoder(self, load_encoder):
        encoder = nn.Conv2d(3, 512, 1).requires_grad_(False)
        encoder.forward_features = lambda x: encoder(x[:, :, :7, :7])
        load_encoder.return_value = encoder
        vocab = build_vocabulary(["black bird"])
        model = CaptionModel(vocab, embedding_dim=8, hidden_dim=16, dropout=0).eval()
        images = torch.randn(2, 3, 224, 224)
        tokens = torch.tensor([[vocab[w] for w in words] for words in (
            ("<start>", "black", "bird", "<end>"), ("<start>", "bird", "<end>", "<pad>"))])
        batches = list(zip(images.split(1), tokens.split(1)))
        with torch.no_grad():
            logits, _ = model(images, tokens)
            valid = tokens[:, 1:] != vocab["<pad>"]
            expected = nn.functional.cross_entropy(logits[valid], tokens[:, 1:][valid])
        loss = run_epoch(model, batches, "cpu", vocab["<pad>"])
        self.assertAlmostEqual(loss, expected.item(), places=5)
        frozen = encoder.weight.detach().clone()
        previous = model.decoder.output.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.decoder.parameters())
        run_epoch(model, batches, "cpu", vocab["<pad>"], optimizer)
        self.assertFalse(encoder.training)
        self.assertTrue(torch.equal(encoder.weight, frozen))
        self.assertFalse(torch.equal(model.decoder.output.weight, previous))
