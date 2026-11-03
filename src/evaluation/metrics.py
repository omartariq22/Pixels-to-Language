"""Evaluation and benchmarking module for bird image classification."""

import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server-side rendering
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: str = "cuda",
    idx_to_label: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Run inference on *data_loader* and compute classification metrics."""
    model.eval()
    model.to(device)

    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[List[float]] = []

    for batch in data_loader:
        images, labels = batch[:2]
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)

        _, predicted = outputs.max(dim=1)

        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    # Aggregate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    # Per-class accuracy
    per_class_correct: Dict[Any, int] = Counter()
    per_class_total: Dict[Any, int] = Counter()
    for pred, label in zip(all_preds, all_labels):
        per_class_total[label] += 1
        if pred == label:
            per_class_correct[label] += 1

    per_class_accuracy: Dict[Any, float] = {}
    for cls_idx in sorted(per_class_total.keys()):
        key = idx_to_label[cls_idx] if idx_to_label else cls_idx
        per_class_accuracy[key] = (
            per_class_correct[cls_idx] / per_class_total[cls_idx]
            if per_class_total[cls_idx] > 0
            else 0.0
        )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_class_accuracy": per_class_accuracy,
        "all_preds": all_preds,
        "all_labels": all_labels,
        "all_probs": all_probs,
    }


def plot_confusion_matrix(
    all_labels: List[int],
    all_preds: List[int],
    idx_to_label: Dict[int, str],
    output_path: str,
    top_n: int = 20,
) -> None:
    """Plot and save a confusion matrix."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    unique_labels = sorted(set(all_labels) | set(all_preds))
    cm = confusion_matrix(all_labels, all_preds, labels=unique_labels)

    fig, ax = plt.subplots(figsize=(24, 22))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix (all classes)", fontsize=16)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("True", fontsize=13)
    ax.set_xticks(range(len(unique_labels)))
    ax.set_yticks(range(len(unique_labels)))
    # Only show tick labels if the number of classes is manageable
    if len(unique_labels) <= 50:
        label_names = [idx_to_label.get(i, str(i)) for i in unique_labels]
        ax.set_xticklabels(label_names, rotation=90, fontsize=6)
        ax.set_yticklabels(label_names, fontsize=6)
    else:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(str(output), dpi=150)
    plt.close(fig)
    logger.info(f"Full confusion matrix saved to {output}")

    confused_pairs: List[Tuple[int, int, int]] = []
    for i_idx, i in enumerate(unique_labels):
        for j_idx, j in enumerate(unique_labels):
            if i != j and cm[i_idx, j_idx] > 0:
                confused_pairs.append((i, j, int(cm[i_idx, j_idx])))
    confused_pairs.sort(key=lambda x: x[2], reverse=True)
    top_pairs = confused_pairs[:top_n]

    if not top_pairs:
        logger.info("No off-diagonal confusion entries to plot.")
        return

    pair_labels = [
        f"{idx_to_label.get(t, str(t))} → {idx_to_label.get(p, str(p))}"
        for t, p, _ in top_pairs
    ]
    counts = [c for _, _, c in top_pairs]

    fig2, ax2 = plt.subplots(figsize=(12, max(6, top_n * 0.35)))
    y_pos = np.arange(len(pair_labels))
    ax2.barh(y_pos, counts, color="coral")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(pair_labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Misclassification Count")
    ax2.set_title(f"Top-{top_n} Most Confused Class Pairs", fontsize=14)
    fig2.tight_layout()

    top_n_path = output.with_name(output.stem + f"_top{top_n}" + output.suffix)
    fig2.savefig(str(top_n_path), dpi=150)
    plt.close(fig2)
    logger.info(f"Top-{top_n} confused pairs plot saved to {top_n_path}")


