import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.visualization.compare_colorization import rank_test_images, select_examples


class ColorizationVisualizationTests(unittest.TestCase):
    def test_ranking_and_distinct_reproducible_samples(self):
        images = torch.tensor([.3, .7, .1, .2, .5, .4, .6]).view(-1, 1, 1, 1)
        loader = DataLoader(TensorDataset(images, torch.zeros_like(images)), batch_size=3)
        scores = rank_test_images(torch.nn.Identity(), loader, torch.device("cpu"))
        groups = select_examples(scores, count=2)
        self.assertEqual(groups["best"], [2, 3])
        self.assertEqual(groups["worst"], [1, 6])
        self.assertEqual(groups, select_examples(scores, count=2))
        self.assertEqual(len(set().union(*groups.values())), 6)

    def test_shuffled_loader_is_rejected(self):
        images = torch.zeros(4, 3, 2, 2)
        loader = DataLoader(TensorDataset(images, images), shuffle=True)
        with self.assertRaises(ValueError):
            rank_test_images(torch.nn.Identity(), loader, torch.device("cpu"))
