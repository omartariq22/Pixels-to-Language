import unittest

import torch

from src.generate_captions import decode


VOCAB = {"<pad>": 0, "<unk>": 1, "<start>": 2, "<end>": 3, "red": 4, "bird": 5}


class ScriptedDecoder:
    def init_state(self, features):
        return features, features

    def step(self, features, previous, state):
        # Red wins locally, but "bird <end>" has the highest joint probability.
        logits = torch.full((len(previous), len(VOCAB)), -100.0)
        logits[:, 3:] = torch.tensor([0.0, 0.0, 0.0])
        logits[previous == 2, 3:] = torch.tensor([-100.0, 0.4, 0.0])
        logits[previous == 4, 5] = 0.1
        logits[previous == 5, 3] = 10.0
        # The second image always predicts red, exercising the length limit.
        logits[features[:, 0] == 1, 4] = 20.0
        return logits, state, None


class CaptionGenerationTests(unittest.TestCase):
    def test_beam_search_and_independent_stopping(self):
        features = torch.tensor([[0.0], [1.0]])
        decoder = ScriptedDecoder()
        self.assertEqual(decode(decoder, features, VOCAB, 1, 4), ["red bird", "red red red red"])
        self.assertEqual(decode(decoder, features, VOCAB, 2, 4), ["bird", "red red red red"])

    def test_invalid_limits(self):
        for width, length in [(0, 30), (4, 30), (1, 0)]:
            with self.assertRaises(ValueError):
                decode(ScriptedDecoder(), torch.zeros(1, 1), VOCAB, width, length)
