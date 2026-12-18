"""Preview real loader batches with python -m src.visualization.colorization_pairs."""
from pathlib import Path

import torch
from matplotlib.figure import Figure

from src.data.dataset import load_splits
from src.data.tasks import make_task_loaders


def check_pairs(gray, rgb):
    if gray.shape != rgb.shape or rgb.shape[1:] != (3, 224, 224):
        raise ValueError(f"Unexpected batch shapes: {gray.shape}, {rgb.shape}")
    for batch in (gray, rgb):
        if not torch.isfinite(batch).all() or batch.min() < 0 or batch.max() > 1:
            raise ValueError("Expected finite pixel values between zero and one")
    # Compare every channel against luminance computed at the same RGB coordinates.
    red, green, blue = rgb.unbind(dim=1)
    luminance = 0.2989 * red + 0.587 * green + 0.114 * blue
    torch.testing.assert_close(gray, luminance[:, None].expand_as(gray), atol=1e-6, rtol=0)
    torch.testing.assert_close(gray, gray[:, :1].expand_as(gray), atol=0, rtol=0)


def save_preview(gray, rgb, path):
    fig = Figure(figsize=(10, 8.3), facecolor="#f5f7fa")
    fig.suptitle("Colorization training pairs", fontsize=19, weight="bold", y=.977)
    fig.text(.5, .928, "CUB-200-2011   /   Training set   /   224 × 224 pixels",
             ha="center", color="#49586a", fontsize=11)
    for column, left in enumerate((.035, .525)):
        for side, (batch, title) in enumerate(((gray, "Grayscale input"), (rgb, "RGB target"))):
            x = left + .225 * side
            fig.text(x + .1075, .877, title, ha="center", weight="bold", color="#135764")
            for row in range(3):
                ax = fig.add_axes([x, .59 - .276 * row, .215, .26])
                ax.imshow(batch[2 * row + column].permute(1, 2, 0).numpy())
                ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    torch.manual_seed(42)
    config = {"seed": 42, "data": {"img_size": 224, "batch_size": 16, "val_split": .2}}
    loaders, _, _ = make_task_loaders(*load_splits("data"), config)
    for split, loader in loaders["colorization"].items():
        gray, rgb = next(iter(loader))
        check_pairs(gray, rgb)
        print(f"{split}: checked {len(gray)} pairs")
        if split == "train":
            save_preview(gray, rgb, Path("outputs/colorization/training_pairs.png"))


if __name__ == "__main__":
    main()
