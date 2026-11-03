"""Exploratory Data Analysis (EDA) utilities for CUB-200-2011."""

from __future__ import annotations

import logging
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from src.data.captions import clean_captions

matplotlib.use("Agg")  # non-interactive backend; safe for scripts & notebooks
logger = logging.getLogger(__name__)

# Consistent style across all plots
plt.style.use("seaborn-v0_8-whitegrid")


def _ensure_dir(path: Path) -> Path:
    """Create *path* (and parents) if it doesn't exist and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _parse_captions(description: str) -> List[str]:
    """Split a ``description`` field into cleaned caption strings."""
    return clean_captions(description)


def analyze_class_distribution(
    dataset: Any,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Plot and return class-frequency statistics."""
    labels: List[str] = dataset["label"]
    counter = Counter(labels)
    counts = np.array(sorted(counter.values()))

    stats: Dict[str, Any] = {
        "num_classes": len(counter),
        "min_count": int(counts.min()),
        "max_count": int(counts.max()),
        "mean_count": float(counts.mean()),
        "std_count": float(counts.std()),
        "class_counts": dict(counter),
    }

    print("=" * 60)
    print("CLASS DISTRIBUTION")
    print("=" * 60)
    print(f"  Number of classes : {stats['num_classes']}")
    print(f"  Images per class  : min={stats['min_count']}, "
          f"max={stats['max_count']}, "
          f"mean={stats['mean_count']:.1f}, "
          f"std={stats['std_count']:.1f}")
    print(f"  Total images      : {len(labels)}")

    # Identify most/least populated classes
    sorted_classes = counter.most_common()
    print(f"  Top-5 classes     : {sorted_classes[:5]}")
    print(f"  Bottom-5 classes  : {sorted_classes[-5:]}")
    print()

    sorted_items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
    class_names = [c[0] for c in sorted_items]
    class_counts = [c[1] for c in sorted_items]

    fig, ax = plt.subplots(figsize=(max(24, len(counter) * 0.18), 8))
    ax.bar(range(len(class_names)), class_counts, color="steelblue", edgecolor="none")
    ax.set_xlabel("Class (sorted by frequency)", fontsize=12)
    ax.set_ylabel("Number of Images", fontsize=12)
    ax.set_title("CUB-200-2011 — Images per Class", fontsize=14)

    # For 200 classes we skip x-tick labels to avoid clutter; show every 10th
    tick_step = max(1, len(class_names) // 20)
    ax.set_xticks(range(0, len(class_names), tick_step))
    ax.set_xticklabels(
        [class_names[i] for i in range(0, len(class_names), tick_step)],
        rotation=90,
        fontsize=7,
        ha="center",
    )

    ax.axhline(stats["mean_count"], color="red", linestyle="--", linewidth=1,
               label=f"Mean = {stats['mean_count']:.1f}")
    ax.legend(fontsize=10)
    fig.tight_layout()

    if output_dir:
        save_path = _ensure_dir(Path(output_dir)) / "class_distribution.png"
        fig.savefig(str(save_path), dpi=150)
        logger.info("Saved class distribution plot to %s", save_path)
    plt.close(fig)

    return stats


def analyze_image_sizes(
    dataset: Any,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyse and plot image spatial dimensions."""
    widths: List[int] = []
    heights: List[int] = []
    aspect_ratios: List[float] = []

    for sample in dataset:
        img: Image.Image = sample["image"]
        w, h = img.size
        widths.append(w)
        heights.append(h)
        aspect_ratios.append(w / h if h > 0 else 0.0)

    w_arr = np.array(widths)
    h_arr = np.array(heights)
    ar_arr = np.array(aspect_ratios)

    stats: Dict[str, Any] = {
        "width_min": int(w_arr.min()), "width_max": int(w_arr.max()),
        "width_mean": float(w_arr.mean()), "width_std": float(w_arr.std()),
        "height_min": int(h_arr.min()), "height_max": int(h_arr.max()),
        "height_mean": float(h_arr.mean()), "height_std": float(h_arr.std()),
        "aspect_ratio_min": float(ar_arr.min()),
        "aspect_ratio_max": float(ar_arr.max()),
        "aspect_ratio_mean": float(ar_arr.mean()),
    }

    print("=" * 60)
    print("IMAGE SIZES")
    print("=" * 60)
    print(f"  Width  — min: {stats['width_min']}, max: {stats['width_max']}, "
          f"mean: {stats['width_mean']:.1f}")
    print(f"  Height — min: {stats['height_min']}, max: {stats['height_max']}, "
          f"mean: {stats['height_mean']:.1f}")
    print(f"  Aspect ratio — min: {stats['aspect_ratio_min']:.2f}, "
          f"max: {stats['aspect_ratio_max']:.2f}, "
          f"mean: {stats['aspect_ratio_mean']:.2f}")
    print()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].hist(widths, bins=50, color="steelblue", edgecolor="white")
    axes[0].set_title("Image Widths", fontsize=13)
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Count")

    axes[1].hist(heights, bins=50, color="darkorange", edgecolor="white")
    axes[1].set_title("Image Heights", fontsize=13)
    axes[1].set_xlabel("Height (px)")
    axes[1].set_ylabel("Count")

    axes[2].hist(aspect_ratios, bins=50, color="seagreen", edgecolor="white")
    axes[2].set_title("Aspect Ratios (W / H)", fontsize=13)
    axes[2].set_xlabel("Aspect Ratio")
    axes[2].set_ylabel("Count")

    fig.suptitle("CUB-200-2011 — Image Dimension Analysis", fontsize=14, y=1.02)
    fig.tight_layout()

    if output_dir:
        save_path = _ensure_dir(Path(output_dir)) / "image_sizes.png"
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        logger.info("Saved image-size plot to %s", save_path)
    plt.close(fig)

    return stats


def analyze_captions(
    dataset: Any,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyse caption-level text statistics and plot distributions."""
    all_captions: List[str] = []
    captions_per_image: List[int] = []
    caption_lengths: List[int] = []  # in words

    for sample in dataset:
        caps = _parse_captions(sample["description"])
        captions_per_image.append(len(caps))
        for c in caps:
            all_captions.append(c)
            caption_lengths.append(len(c.split()))

    # Word-level statistics
    word_counter: Counter = Counter()
    for cap in all_captions:
        word_counter.update(cap.lower().split())

    vocab_size = len(word_counter)
    len_arr = np.array(caption_lengths)

    stats: Dict[str, Any] = {
        "total_captions": len(all_captions),
        "captions_per_image_mean": float(np.mean(captions_per_image)),
        "captions_per_image_min": int(np.min(captions_per_image)),
        "captions_per_image_max": int(np.max(captions_per_image)),
        "caption_length_words_mean": float(len_arr.mean()),
        "caption_length_words_std": float(len_arr.std()),
        "caption_length_words_min": int(len_arr.min()),
        "caption_length_words_max": int(len_arr.max()),
        "vocabulary_size": vocab_size,
        "top_30_words": word_counter.most_common(30),
    }

    print("=" * 60)
    print("CAPTION ANALYSIS")
    print("=" * 60)
    print(f"  Total captions          : {stats['total_captions']}")
    print(f"  Captions per image      : min={stats['captions_per_image_min']}, "
          f"max={stats['captions_per_image_max']}, "
          f"mean={stats['captions_per_image_mean']:.1f}")
    print(f"  Caption length (words)  : min={stats['caption_length_words_min']}, "
          f"max={stats['caption_length_words_max']}, "
          f"mean={stats['caption_length_words_mean']:.1f}, "
          f"std={stats['caption_length_words_std']:.1f}")
    print(f"  Vocabulary size         : {vocab_size}")
    print(f"  Top-10 words            : {word_counter.most_common(10)}")
    print()

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # 3a. Captions per image
    axes[0].hist(captions_per_image, bins=range(
        min(captions_per_image), max(captions_per_image) + 2),
        color="steelblue", edgecolor="white", align="left")
    axes[0].set_title("Captions per Image", fontsize=13)
    axes[0].set_xlabel("Number of Captions")
    axes[0].set_ylabel("Count")

    # 3b. Caption length distribution
    axes[1].hist(caption_lengths, bins=50, color="darkorange", edgecolor="white")
    axes[1].set_title("Caption Length (words)", fontsize=13)
    axes[1].set_xlabel("Number of Words")
    axes[1].set_ylabel("Count")

    # 3c. Top-30 word frequency
    top_words = word_counter.most_common(30)
    words = [w for w, _ in top_words]
    freqs = [f for _, f in top_words]
    axes[2].barh(words[::-1], freqs[::-1], color="seagreen", edgecolor="none")
    axes[2].set_title("Top-30 Words", fontsize=13)
    axes[2].set_xlabel("Frequency")

    fig.suptitle("CUB-200-2011 — Caption Text Analysis", fontsize=14, y=1.02)
    fig.tight_layout()

    if output_dir:
        save_path = _ensure_dir(Path(output_dir)) / "caption_analysis.png"
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        logger.info("Saved caption analysis plot to %s", save_path)
    plt.close(fig)

    return stats


def show_samples(
    dataset: Any,
    n: int = 16,
    output_dir: Optional[str] = None,
) -> None:
    """Display a grid of sample images with labels and one caption each."""
    n = min(n, len(dataset))
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    axes = np.asarray(axes).flatten()

    # Evenly-spaced indices to show diversity
    indices = np.linspace(0, len(dataset) - 1, n, dtype=int)

    for ax_idx, data_idx in enumerate(indices):
        sample = dataset[int(data_idx)]
        img: Image.Image = sample["image"]
        label: str = sample["label"]
        captions = _parse_captions(sample["description"])
        caption = captions[0] if captions else ""

        axes[ax_idx].imshow(img)
        axes[ax_idx].set_title(
            textwrap.fill(label, width=30),
            fontsize=9,
            fontweight="bold",
        )
        axes[ax_idx].set_xlabel(
            textwrap.fill(caption, width=45),
            fontsize=7,
            wrap=True,
        )
        axes[ax_idx].set_xticks([])
        axes[ax_idx].set_yticks([])

    # Hide unused axes
    for ax_idx in range(n, len(axes)):
        axes[ax_idx].axis("off")

    fig.suptitle("CUB-200-2011 — Sample Images", fontsize=14)
    fig.tight_layout()

    if output_dir:
        save_path = _ensure_dir(Path(output_dir)) / "sample_images.png"
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        logger.info("Saved sample images to %s", save_path)
    plt.close(fig)

    print(f"Displayed {n} sample images.")


def show_augmentation_examples(
    dataset: Any,
    transform: Any,
    n: int = 4,
    num_augmentations: int = 4,
    output_dir: Optional[str] = None,
) -> None:
    """Show original images beside several augmented versions."""
    from torchvision.transforms.functional import to_pil_image

    from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

    n = min(n, len(dataset))
    cols = 1 + num_augmentations  # original + augmented copies
    fig, axes = plt.subplots(n, cols, figsize=(4 * cols, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    indices = np.linspace(0, len(dataset) - 1, n, dtype=int)

    # Pre-compute inverse normalization
    inv_mean = [-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]
    inv_std = [1.0 / s for s in IMAGENET_STD]
    from torchvision import transforms as T
    inv_normalize = T.Normalize(mean=inv_mean, std=inv_std)

    for row, data_idx in enumerate(indices):
        sample = dataset[int(data_idx)]
        img: Image.Image = sample["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Original
        axes[row, 0].imshow(img)
        axes[row, 0].set_title("Original", fontsize=10)
        axes[row, 0].axis("off")

        # Augmented versions
        for col in range(1, cols):
            aug_tensor = transform(img)
            # Undo normalization for display
            aug_display = inv_normalize(aug_tensor).clamp(0, 1)
            aug_pil = to_pil_image(aug_display)
            axes[row, col].imshow(aug_pil)
            axes[row, col].set_title(f"Aug {col}", fontsize=10)
            axes[row, col].axis("off")

    fig.suptitle("CUB-200-2011 — Augmentation Examples", fontsize=14)
    fig.tight_layout()

    if output_dir:
        save_path = _ensure_dir(Path(output_dir)) / "augmentation_examples.png"
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        logger.info("Saved augmentation examples to %s", save_path)
    plt.close(fig)

    print(f"Displayed {n} images × {num_augmentations} augmentations.")


def show_grayscale_pairs(
    dataset: Any,
    n: int = 4,
    output_dir: Optional[str] = None,
) -> None:
    """Show original RGB images side-by-side with their grayscale conversions."""
    n = min(n, len(dataset))
    fig, axes = plt.subplots(n, 2, figsize=(10, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    indices = np.linspace(0, len(dataset) - 1, n, dtype=int)

    for row, data_idx in enumerate(indices):
        sample = dataset[int(data_idx)]
        img: Image.Image = sample["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")

        gray = img.convert("L")

        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"RGB — {sample['label']}", fontsize=10)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(gray, cmap="gray")
        axes[row, 1].set_title("Grayscale", fontsize=10)
        axes[row, 1].axis("off")

    fig.suptitle("CUB-200-2011 — RGB vs Grayscale", fontsize=14)
    fig.tight_layout()

    if output_dir:
        save_path = _ensure_dir(Path(output_dir)) / "grayscale_pairs.png"
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        logger.info("Saved grayscale pairs to %s", save_path)
    plt.close(fig)

    print(f"Displayed {n} RGB / grayscale pairs.")


def check_data_quality(
    dataset: Any,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run data-quality heuristics and print a report."""
    file_names: List[str] = []
    modes: List[str] = []
    small_images: List[Tuple[str, int, int]] = []
    large_images: List[Tuple[str, int, int]] = []
    low_variance: List[str] = []
    missing_descriptions: List[str] = []
    non_rgb_images: List[Tuple[str, str]] = []

    SMALL_THRESHOLD = 32
    LARGE_THRESHOLD = 2000

    for sample in dataset:
        fname = sample["file_name"]
        file_names.append(fname)

        img: Image.Image = sample["image"]
        w, h = img.size
        mode = img.mode
        modes.append(mode)

        if mode != "RGB":
            non_rgb_images.append((fname, mode))

        if w < SMALL_THRESHOLD or h < SMALL_THRESHOLD:
            small_images.append((fname, w, h))

        if w > LARGE_THRESHOLD or h > LARGE_THRESHOLD:
            large_images.append((fname, w, h))

        # Variance check (convert to numpy)
        try:
            arr = np.array(img.convert("RGB")).astype(np.float32)
            if arr.std() < 1.0:
                low_variance.append(fname)
        except Exception:
            low_variance.append(fname)  # treat errors as suspect

        desc = sample.get("description", "")
        if not desc or not desc.strip():
            missing_descriptions.append(fname)

    # Duplicate filenames
    fname_counter = Counter(file_names)
    duplicates = {k: v for k, v in fname_counter.items() if v > 1}

    results: Dict[str, Any] = {
        "total_images": len(dataset),
        "duplicate_filenames": duplicates,
        "num_duplicates": len(duplicates),
        "small_images": small_images,
        "large_images": large_images,
        "non_rgb_images": non_rgb_images,
        "low_variance_images": low_variance,
        "missing_descriptions": missing_descriptions,
        "mode_distribution": dict(Counter(modes)),
    }

    print("=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)
    print(f"  Total images             : {results['total_images']}")
    print(f"  Duplicate file names     : {results['num_duplicates']}")
    if duplicates:
        for k, v in list(duplicates.items())[:10]:
            print(f"      {k}: {v} occurrences")
    print(f"  Small images (<{SMALL_THRESHOLD}px)  : {len(small_images)}")
    print(f"  Large images (>{LARGE_THRESHOLD}px) : {len(large_images)}")
    print(f"  Non-RGB images           : {len(non_rgb_images)}")
    if non_rgb_images:
        for fname, m in non_rgb_images[:10]:
            print(f"      {fname}: mode={m}")
    print(f"  Low-variance (suspect)   : {len(low_variance)}")
    print(f"  Missing descriptions     : {len(missing_descriptions)}")
    print(f"  Image mode distribution  : {results['mode_distribution']}")
    print()

    if output_dir:
        report_path = _ensure_dir(Path(output_dir)) / "data_quality_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            for key, value in results.items():
                f.write(f"{key}: {value}\n")
        logger.info("Saved data quality report to %s", report_path)

    return results


def run_full_eda(
    train_dataset: Any,
    test_dataset: Any,
    output_dir: str,
    img_size: int = 224,
) -> Dict[str, Any]:
    """Execute every EDA analysis and save all artefacts to *output_dir*."""
    from src.data.transforms import get_train_transforms

    out = Path(output_dir)
    train_out = str(out / "train")
    test_out = str(out / "test")

    results: Dict[str, Any] = {}

    print("\n" + "#" * 60)
    print("# FULL EDA — TRAINING SET")
    print("#" * 60 + "\n")

    results["train_class_distribution"] = analyze_class_distribution(
        train_dataset, output_dir=train_out,
    )
    results["train_image_sizes"] = analyze_image_sizes(
        train_dataset, output_dir=train_out,
    )
    results["train_captions"] = analyze_captions(
        train_dataset, output_dir=train_out,
    )
    show_samples(train_dataset, n=16, output_dir=train_out)
    show_augmentation_examples(
        train_dataset,
        transform=get_train_transforms(img_size),
        n=4,
        output_dir=train_out,
    )
    show_grayscale_pairs(train_dataset, n=4, output_dir=train_out)
    results["train_quality"] = check_data_quality(
        train_dataset, output_dir=train_out,
    )

    print("\n" + "#" * 60)
    print("# FULL EDA — TEST SET")
    print("#" * 60 + "\n")

    results["test_class_distribution"] = analyze_class_distribution(
        test_dataset, output_dir=test_out,
    )
    results["test_image_sizes"] = analyze_image_sizes(
        test_dataset, output_dir=test_out,
    )
    results["test_captions"] = analyze_captions(
        test_dataset, output_dir=test_out,
    )
    show_samples(test_dataset, n=16, output_dir=test_out)
    show_grayscale_pairs(test_dataset, n=4, output_dir=test_out)
    results["test_quality"] = check_data_quality(
        test_dataset, output_dir=test_out,
    )

    print("\n" + "=" * 60)
    print("Full EDA complete. All outputs saved to:", output_dir)
    print("=" * 60 + "\n")

    return results
