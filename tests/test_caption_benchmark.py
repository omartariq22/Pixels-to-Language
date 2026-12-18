import unittest

from PIL import Image
import torch
from torchvision import transforms

from src.data.transforms import get_eval_crop, get_test_transforms, IMAGENET_MEAN, IMAGENET_STD
from src.evaluation.benchmark_captioning import checked_rows


class CaptionBenchmarkTests(unittest.TestCase):
    def test_evaluation_crop_matches_original_pipeline(self):
        image = Image.effect_noise((380, 290), 40).convert("RGB")
        expected = transforms.CenterCrop(224)(transforms.Resize(256)(image))
        self.assertEqual(get_eval_crop()(image).tobytes(), expected.tobytes())
        tensor = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(transforms.ToTensor()(expected))
        torch.testing.assert_close(get_test_transforms(224)(image), tensor)

    def test_match_image_ids_and_references_before_reusing_predictions(self):
        test = {"file_name": ["a", "b"], "description": ["a bird", "another bird"]}
        predictions = [dict(index=i, file_name=name, references=[test["description"][i]],
                            beam="a caption", greedy="irrelevant")
                       for i, name in enumerate(test["file_name"])]
        rows = checked_rows(test, predictions)
        self.assertEqual(rows[0]["beam"], "a caption")
        self.assertNotIn("greedy", rows[0])
        for bad in (predictions[::-1], predictions[:1], [predictions[0], dict(predictions[1], references=[])]):
            with self.assertRaises(ValueError):
                checked_rows(test, bad)
