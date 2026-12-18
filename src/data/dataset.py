"""CUB images, captions, cleaning and train/validation loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from src.data.captions import clean_captions

from src.data.transforms import (
    get_train_transforms,
    get_val_transforms,
)

from src.utils import save_json


def normalize_labels(dataset):
    """Decode Hugging Face ClassLabel integers to consistent species names."""
    feature = dataset.features.get("label")
    if hasattr(feature, "int2str"):
        names = [feature.int2str(int(label)) for label in dataset["label"]]
        return dataset.add_column("__species_name", names).remove_columns("label").rename_column("__species_name", "label")
    return dataset


class CUBDataset(Dataset):
    """Return an image tensor, a class index and cleaned captions."""

    def __init__(
        self,
        hf_dataset: Any,
        transform: transforms.Compose,
        mode: str = "train",
        label_to_idx: Optional[Dict[str, int]] = None,
    ) -> None:
        if mode not in ("train", "val", "test"):
            raise ValueError(f"mode must be 'train', 'val', or 'test', got '{mode}'")

        self.hf_dataset = hf_dataset
        self.transform = transform
        self.mode = mode

        # Build or reuse label-to-index mapping
        if label_to_idx is not None:
            self.label_to_idx = label_to_idx
        else:
            unique_labels = sorted(set(hf_dataset["label"]))
            self.label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}

        self.idx_to_label: Dict[int, str] = {
            v: k for k, v in self.label_to_idx.items()
        }
        self.num_classes: int = len(self.label_to_idx)


    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, List[str]]:
        """Return ``(image_tensor, label_idx, captions)`` for *index*."""
        sample = self.hf_dataset[index]

        image: Image.Image = sample["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")
        image_tensor: torch.Tensor = self.transform(image)

        label_str: str = sample["label"]
        label_idx: int = self.label_to_idx[label_str]

        raw_description: str = sample.get("description", "")
        captions = clean_captions(raw_description)

        return image_tensor, label_idx, captions


def _stratified_split_indices(
    labels: List[Any],
    val_fraction: float,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Return ``(train_indices, val_indices)`` with stratified sampling."""
    import random
    from collections import defaultdict

    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")

    rng = random.Random(seed)

    class_indices: Dict[Any, List[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        class_indices[lbl].append(idx)

    train_indices: List[int] = []
    val_indices: List[int] = []

    for _lbl in sorted(class_indices.keys()):
        idxs = class_indices[_lbl]
        rng.shuffle(idxs)
        if len(idxs) < 2:
            raise ValueError(f"Class {_lbl!r} needs at least two samples")
        n_val = min(len(idxs) - 1, max(1, int(len(idxs) * val_fraction)))
        val_indices.extend(idxs[:n_val])
        train_indices.extend(idxs[n_val:])

    return train_indices, val_indices


def _collate_fn(
    batch: List[Tuple[torch.Tensor, int, List[str]]],
) -> Tuple[torch.Tensor, torch.Tensor, List[List[str]]]:
    """Custom collate that stacks images/labels and keeps captions as lists."""
    images, labels, captions = zip(*batch)
    images = torch.stack(images, dim=0)
    labels = torch.tensor(labels, dtype=torch.long)
    return images, labels, list(captions)


def load_splits(data_dir, clean=True):
    from datasets import load_from_disk
    root = Path(data_dir)
    if not (root / "cub_train").exists() or not (root / "cub_test").exists():
        raise FileNotFoundError("Run python download_data.py first (expected data/cub_train and data/cub_test).")
    train = normalize_labels(load_from_disk(str(root / "cub_train")))
    test = normalize_labels(load_from_disk(str(root / "cub_test")))
    manifest = root / "cleaning.json"
    if clean and manifest.exists():
        excluded = set(json.loads(manifest.read_text(encoding="utf-8"))["excluded_training_files"])
        train = train.select([i for i, name in enumerate(train["file_name"]) if name not in excluded])
    return train, test


def split_training_data(raw, config, output_dir=None):
    """Use the same species mapping and image split for every task."""
    data = config["data"]
    seed = config.get("seed", 42)
    labels = sorted(set(raw["label"]))
    mapping = {name: i for i, name in enumerate(labels)}
    train_ids, val_ids = _stratified_split_indices(list(raw["label"]), data.get("val_split", .2), seed)
    if output_dir:
        file_names = list(raw["file_name"])
        save_json(Path(output_dir) / "splits.json", {
            "seed": seed, "train_indices": train_ids, "val_indices": val_ids,
            "train_files": [file_names[i] for i in train_ids],
            "val_files": [file_names[i] for i in val_ids],
            "label_to_idx": mapping,
        })
    return train_ids, val_ids, mapping


def make_loaders(raw, config, output_dir=None):
    """Classification loaders for the existing training workflow."""
    data = config["data"]
    seed = config.get("seed", 42)
    train_ids, val_ids, mapping = split_training_data(raw, config, output_dir)
    size = data.get("img_size", 224)
    train_transform = get_train_transforms(size, data.get("gentle_crop", False))
    train = Subset(CUBDataset(raw, train_transform, label_to_idx=mapping), train_ids)
    val = Subset(CUBDataset(raw, get_val_transforms(size), mode="val", label_to_idx=mapping), val_ids)
    kwargs = dict(batch_size=data.get("batch_size", 32), num_workers=data.get("num_workers", 0),
                  collate_fn=_collate_fn, pin_memory=torch.cuda.is_available(),
                  persistent_workers=data.get("num_workers", 0) > 0)
    generator = torch.Generator().manual_seed(seed)
    return (DataLoader(train, shuffle=True, generator=generator, **kwargs),
            DataLoader(val, shuffle=False, **kwargs), mapping)
