import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.data.captions import build_vocabulary
from src.data.tasks import caption_batch
from src.models.captioning import BahdanauAttention, CaptionDecoder, CaptionEmbedding, CaptionEncoder
from src.models.classifier import get_model


class CaptionEncoderTests(unittest.TestCase):
    @patch("src.models.captioning.load_shared_encoder")
    def test_training_keeps_spatial_encoder_frozen(self, load_encoder):
        model = get_model({"model_type": "transfer", "model_name": "resnet18",
                           "num_classes": 200, "pretrained": False})
        load_encoder.return_value = model.get_encoder().requires_grad_(False)
        encoder = CaptionEncoder()
        load_encoder.assert_called_once_with(freeze=True)
        head = nn.Conv2d(512, 1, 1)
        nn.Sequential(encoder, head).train()
        self.assertFalse(any(module.training for module in encoder.modules()))
        images = torch.rand(2, 3, 224, 224, requires_grad=True)
        features = encoder(images)
        self.assertEqual(features.shape, (2, 512, 7, 7))
        self.assertFalse(features.requires_grad)
        head(features).mean().backward()
        self.assertIsNotNone(head.weight.grad)
        self.assertIsNone(images.grad)
        with self.assertRaises(ValueError):
            encoder(images[:, :1])


class CaptionEmbeddingTests(unittest.TestCase):
    def test_padded_batch_and_word_gradients(self):
        vocabulary = build_vocabulary(["black bird"])
        image = torch.zeros(3, 4, 4)
        _, tokens = caption_batch([(image, 0, ["black bird"]), (image, 0, ["bird"])],
                                  vocabulary, training=False)
        embedding = CaptionEmbedding(vocabulary)
        vectors = embedding(tokens)
        self.assertEqual(vectors.shape, (2, 4, 256))
        torch.testing.assert_close(vectors[0, 2], vectors[1, 1])
        self.assertEqual(vectors[1, -1].count_nonzero().item(), 0)
        vectors.sum().backward()
        grad = embedding.weight.grad
        self.assertEqual(grad[vocabulary["<pad>"]].count_nonzero().item(), 0)
        torch.testing.assert_close(grad[vocabulary["bird"]], torch.full((256,), 2.0))


class AttentionTests(unittest.TestCase):
    def test_context_weights_and_gradients(self):
        attention = BahdanauAttention(hidden_dim=32)
        features = torch.randn(2, 512, 7, 7)
        hidden = torch.randn(2, 32, requires_grad=True)
        context, weights = attention(features, hidden)
        self.assertEqual(weights.shape, (2, 49))
        self.assertTrue((weights >= 0).all())
        torch.testing.assert_close(weights.sum(1), torch.ones(2))
        expected = (features * weights.view(2, 1, 7, 7)).sum((2, 3))
        torch.testing.assert_close(context, expected)
        context.square().mean().backward()
        for tensor in (hidden, *attention.parameters()):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_single_image_and_mismatched_batch(self):
        attention = BahdanauAttention()
        features = torch.randn(1, 512, 7, 7)
        context, weights = attention(features, torch.zeros(1, 512))
        self.assertEqual(context.shape, (1, 512))
        self.assertEqual(weights.shape, (1, 49))
        with self.assertRaises(ValueError):
            attention(features, torch.zeros(2, 512))


class CaptionDecoderTests(unittest.TestCase):
    def test_teacher_forcing_matches_single_word_steps(self):
        vocab = build_vocabulary(["black bird"])
        decoder = CaptionDecoder(vocab).eval()
        features = torch.randn(1, 512, 7, 7)
        tokens = torch.tensor([[vocab[w] for w in ("<start>", "black", "bird", "<end>")]])
        scores, weights = decoder(features, tokens)
        self.assertEqual(scores.shape, (1, 3, len(vocab)))
        self.assertEqual(weights.shape, (1, 3, 49))
        state = decoder.init_state(features)
        for i in range(3):
            logits, state, attention = decoder.step(features, tokens[:, i], state)
            torch.testing.assert_close(scores[:, i], logits)
            torch.testing.assert_close(weights[:, i], attention)

    def test_padded_captions_backpropagate(self):
        vocab = build_vocabulary(["black bird"])
        decoder = CaptionDecoder(vocab, hidden_dim=32, embedding_dim=16)
        image = torch.zeros(3, 4, 4)
        _, tokens = caption_batch([(image, 0, ["black bird"]), (image, 0, ["bird"])],
                                  vocab, training=False)
        scores, _ = decoder(torch.randn(2, 512, 7, 7), tokens)
        loss = nn.CrossEntropyLoss(ignore_index=vocab["<pad>"])(scores.transpose(1, 2), tokens[:, 1:])
        loss.backward()
        for name, param in decoder.named_parameters():
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0, name)
