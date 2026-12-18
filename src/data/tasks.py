"""Build task-specific batches from the same CUB images."""
import random
from functools import partial

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import functional as F

from src.data.captions import build_vocabulary, encode_caption
from src.data.dataset import CUBDataset, split_training_data
from src.data.transforms import get_train_transforms, get_val_transforms, get_color_transforms


def classification_batch(samples):
    images, labels, _ = zip(*samples)
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


def colorization_batch(samples):
    # Derive grayscale after cropping so every pixel matches its target.
    rgb = torch.stack([image for image, _, _ in samples])
    return F.rgb_to_grayscale(rgb, num_output_channels=3), rgb


def caption_batch(samples, vocabulary, training):
    images, _, references = zip(*samples)
    sequences = []
    for captions in references:
        if not captions:
            raise ValueError("Captioning requires at least one caption per image")
        caption = random.choice(captions) if training else captions[0]
        sequences.append(torch.tensor(encode_caption(caption, vocabulary)))
    tokens = pad_sequence(sequences, batch_first=True, padding_value=vocabulary["<pad>"])
    return torch.stack(images), tokens


def make_task_loaders(raw_train, test, config):
    """Return loaders[task][split], species IDs and training vocabulary."""
    train_ids, val_ids, labels = split_training_data(raw_train, config)
    descriptions = raw_train["description"]
    vocabulary = build_vocabulary(descriptions[i] for i in train_ids)
    data = config["data"]
    size = data.get("img_size", 224)
    loaders = {task: {} for task in ("classification", "colorization", "captioning")}
    for split, raw, indices in (("train", raw_train, train_ids),
                                ("val", raw_train, val_ids), ("test", test, None)):
        training = split == "train"
        # Preserve the colors described by the human captions.
        rgb = get_val_transforms(size)
        tasks = {
            "classification": (get_train_transforms(size, data.get("gentle_crop", False))
                               if training else rgb, classification_batch),
            "colorization": (get_color_transforms(size, training), colorization_batch),
            "captioning": (rgb, partial(caption_batch, vocabulary=vocabulary, training=training)),
        }
        for task, (transform, collate) in tasks.items():
            dataset = CUBDataset(raw, transform, split, labels)
            if indices is not None:
                dataset = Subset(dataset, indices)
            loaders[task][split] = DataLoader(
                dataset, batch_size=data.get("batch_size", 32), shuffle=training,
                num_workers=data.get("num_workers", 0), collate_fn=collate,
                persistent_workers=data.get("num_workers", 0) > 0 and task in ("colorization", "captioning"),
                generator=torch.Generator().manual_seed(config.get("seed", 42)),
            )
    return loaders, labels, vocabulary
