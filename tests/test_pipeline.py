"""Contract checks for split leakage, batching, checkpoints, and Grad-CAM."""
import unittest
import tempfile
from contextlib import chdir
from unittest.mock import patch
from pathlib import Path
import torch
from PIL import Image

from src.data.captions import clean_captions
from src.data.dataset import CUBDataset, _collate_fn, _stratified_split_indices
from src.data.transforms import get_val_transforms
from src.models.classifier import get_model
from src.visualization.gradcam import GradCAM


class PipelineTests(unittest.TestCase):
    def test_mixing_preserves_class_weights_and_validation_labels(self):
        from src.training.trainer import Trainer
        torch.manual_seed(42)
        images = torch.eye(4)[:, :, None, None].expand(4, 4, 16, 16).clone()
        labels = torch.arange(4)
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                    torch.nn.Linear(4, 4))
        config = {"num_classes": 4, "mix_probability": 1.0, "mixup_alpha": .2,
                  "cutmix_alpha": 1., "label_smoothing": .1}
        batch = [(images, labels)]
        trainer = Trainer(model, batch, batch, config, device="cpu")
        for _ in range(16):
            mixed, targets = trainer.mix(images, labels)
            torch.testing.assert_close(mixed.mean(dim=(2, 3)), targets)
        trainer._train_epoch()
        loss, acc = trainer._validate()
        logits = model(images)
        self.assertAlmostEqual(loss, torch.nn.functional.cross_entropy(logits, labels).item())
        self.assertEqual(acc, (logits.argmax(1) == labels).float().mean().item())

    def test_task_splits_and_caption_vocabulary(self):
        from datasets import Dataset
        from src.data.tasks import make_task_loaders
        labels = ["bird"] * 5
        _, held_out = _stratified_split_indices(labels, .2)
        captions = ["blue bird"] * 5
        captions[held_out[0]] = "unseen bird"
        rows = Dataset.from_dict({"label": labels, "description": captions,
                                  "image": [Image.new("RGB", (64, 64), "blue")] * 5})
        test = rows.select([0, 1]).remove_columns("description").add_column(
            "description", ["yellow bird", "bird"])
        loaders, _, vocab = make_task_loaders(rows, test, {"data": {"img_size": 32}})
        for splits in loaders.values():
            self.assertEqual(splits["val"].dataset.indices, held_out)
            self.assertFalse(set(splits["train"].dataset.indices) & set(held_out))
        self.assertNotIn("unseen", vocab)
        self.assertNotIn("yellow", vocab)
        _, tokens = next(iter(loaders["captioning"]["test"]))
        self.assertEqual(tokens[0, 1].item(), vocab["<unk>"])
        self.assertEqual(tokens[1, -1].item(), vocab["<pad>"])

    def test_cleaning_manifest_only_filters_training(self):
        import json
        from datasets import Dataset
        from src.training.workflow import load_splits
        raw = Dataset.from_dict({"label": ["bird", "bird"], "file_name": ["original.jpg", "duplicate.jpg"]})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw.save_to_disk(str(root / "cub_train"))
            raw.save_to_disk(str(root / "cub_test"))
            (root / "cleaning.json").write_text(json.dumps({"excluded_training_files": ["duplicate.jpg"]}))
            train, test = load_splits(root)
            self.assertEqual(list(train["file_name"]), ["original.jpg"])
            self.assertEqual(len(test), 2)
            original_train, _ = load_splits(root, clean=False)
            self.assertEqual(len(original_train), 2)

    def test_training_tracking_and_checkpoint_integration(self):
        import mlflow
        from datasets import Dataset
        from src.training.workflow import train_run, load_checkpoint
        rows = Dataset.from_dict({"image": [Image.new("RGB", (64, 64), (i * 15, 80, 100)) for i in range(12)],
                                  "label": ["a"] * 6 + ["b"] * 6,
                                  "description": ["a bird"] * 12,
                                  "file_name": [f"{i}.jpg" for i in range(12)]})
        config = {"seed": 42, "model": {"model_type": "scratch", "num_classes": 2,
                                       "residual": True, "dropout": .2},
                  "data": {"img_size": 64, "batch_size": 4, "val_split": .2, "num_workers": 0},
                  "training": {"num_epochs": 1, "lr": .0005, "optimizer": "adamw",
                               "scheduler": "cosine", "patience": 2},
                  "tracking": {"experiment_name": "synthetic_contract_check"}}
        # Keep synthetic runs and their MLflow database out of the project outputs.
        self.addCleanup(mlflow.set_tracking_uri, mlflow.get_tracking_uri())
        mlflow.set_tracking_uri("sqlite:///:memory:")
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary), patch.object(mlflow, "set_tracking_uri"):
            result = train_run(config, rows, temporary)
            self.assertGreaterEqual(result["best_val_accuracy"], 0)
            self.assertTrue((Path(temporary) / "encoder.pt").exists())
            model, checkpoint, device = load_checkpoint(Path(temporary) / "best_model.pt")
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(tuple(model(torch.randn(1, 3, 64, 64, device=device)).shape), (1, 2))

    def test_split_is_disjoint_stratified_and_repeatable(self):
        labels = ["a"] * 10 + ["b"] * 10
        train, val = _stratified_split_indices(labels, .2)
        self.assertFalse(set(train) & set(val))
        self.assertEqual(sorted(train + val), list(range(20)))
        self.assertEqual([labels[i] for i in val].count("a"), 2)
        self.assertEqual((train, val), _stratified_split_indices(labels, .2))
        with self.assertRaises(ValueError):
            _stratified_split_indices(labels, 1)

    def test_caption_and_dataset_contract(self):
        self.assertEqual(clean_captions("  brown   bird\r\n\n white bird "), ["brown bird", "white bird"])
        self.assertEqual(clean_captions(None), [])
        rows = [{"image": Image.new("L", (90, 60)), "label": "a", "description": "one bird\ntwo birds"}]
        dataset = CUBDataset(rows, get_val_transforms(64), label_to_idx={"a": 0})
        image, label, captions = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 64, 64))
        images, labels, text = _collate_fn([(image, label, captions)] * 2)
        self.assertEqual(tuple(images.shape), (2, 3, 64, 64))
        self.assertEqual(labels.dtype, torch.long)
        self.assertEqual(len(text), 2)

    def test_huggingface_integer_labels_decode_to_species(self):
        from datasets import Dataset, Features, ClassLabel
        from src.data.dataset import normalize_labels
        raw = Dataset.from_dict({"label": [0, 1, 0]}, features=Features({"label": ClassLabel(names=["bird a", "bird b"])}))
        self.assertEqual(list(normalize_labels(raw)["label"]), ["bird a", "bird b", "bird a"])

    def test_checkpoint_reload_and_gradcam(self):
        torch.set_num_threads(2)
        for settings in ({"model_type": "scratch", "num_classes": 2},
                         {"model_type": "scratch", "num_classes": 2, "residual": True},
                         {"model_type": "transfer", "model_name": "resnet18", "num_classes": 2,
                          "pretrained": False, "freeze_backbone": True}):
            model = get_model(settings).eval()
            image = torch.randn(1, 3, 64, 64)
            expected = model(image).detach()
            encoder = model.get_encoder().eval()
            features = encoder(image)
            self.assertEqual(tuple(features.shape), (1, 512))
            self.assertEqual(tuple(encoder.forward_features(image).shape[-2:]), (2, 2))
            head = model.head if settings["model_type"] == "scratch" else model.backbone.fc
            torch.testing.assert_close(expected, head(features))
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "weights.pt"
                torch.save(model.state_dict(), path)
                restored = get_model(settings).eval()
                restored.load_state_dict(torch.load(path, weights_only=True))
                torch.testing.assert_close(expected, restored(image))
            layer = model.encoder.features[-1] if settings["model_type"] == "scratch" else model.backbone.layer4[-1]
            cam = GradCAM(model, layer)
            heatmap = cam.generate(image)
            self.assertEqual(heatmap.shape, (64, 64))
            self.assertTrue(torch.isfinite(torch.from_numpy(heatmap)).all())
            self.assertGreaterEqual(heatmap.min(), 0)
            self.assertLessEqual(heatmap.max(), 1)
            cam.remove_hooks()


if __name__ == "__main__":
    unittest.main()
