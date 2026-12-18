"""Generate test grids with python -m src.visualization.compare_colorization."""
import random
from pathlib import Path

import torch
from matplotlib.figure import Figure
from torch.utils.data import SequentialSampler

from src.data.tasks import colorization_batch
from src.evaluation.colorization import load_test_models_and_loader


def select_examples(errors, count=5, seed=42):
    if count < 1 or len(errors) < 3 * count:
        raise ValueError("Need enough images for three distinct groups")
    order = sorted(range(len(errors)), key=errors.__getitem__)
    return {
        "best": order[:count],
        "worst": order[-count:][::-1],
        "random": random.Random(seed).sample(order[count:-count], count),
    }


@torch.inference_mode()
def rank_test_images(model, loader, device):
    # Positions in the score list must match the dataset indices used for plotting.
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("Expected the test loader in dataset order")
    errors = []
    for gray, target in loader:
        predicted = model(gray.to(device, memory_format=torch.channels_last))
        errors.extend((predicted - target.to(device)).abs().mean((1, 2, 3)).tolist())
    if len(errors) != len(loader.dataset) or not torch.isfinite(torch.tensor(errors)).all():
        raise ValueError("Expected one finite MAE per test image")
    return errors


@torch.inference_mode()
def save_grid(group, indices, dataset, models, device, path):
    gray, target = colorization_batch([dataset[i] for i in indices])
    inputs = gray.to(device, memory_format=torch.channels_last)
    columns = [gray, models["decoder"](inputs).cpu(), models["finetune"](inputs).cpu(), target]
    titles = ["Grayscale input", "Frozen encoder", "Fine-tuned", "Original RGB"]
    fig = Figure(figsize=(10, 1.25 + 2.7 * len(indices)), facecolor="#f5f7fa")
    fig.suptitle(f"{group.title()} predictions", fontsize=20, weight="bold", y=.988)
    subtitle = {"best": "Lowest fine-tuned MAE", "worst": "Highest fine-tuned MAE",
                "random": "Random sample outside the two extremes"}[group]
    fig.text(.5, .951, f"CUB test set   /   {subtitle}   /   Lower MAE is better",
             ha="center", color="#49586a", fontsize=11)
    axes = fig.subplots(len(indices), 4, squeeze=False)
    fig.subplots_adjust(left=.025, right=.975, bottom=.025, top=.91, wspace=.035, hspace=.17)
    for col, batch in enumerate(columns):
        axes[0, col].set_title(titles[col], weight="bold", color="#135764", pad=9)
        for row, ax in enumerate(axes[:, col]):
            ax.imshow(batch[row].permute(1, 2, 0).numpy())
            ax.axis("off")
            if col < 3:
                label = f"MAE {(batch[row] - target[row]).abs().mean().item():.4f}"
            else:
                label = f"Test index {indices[row]}"
            ax.text(.5, -.075, label, transform=ax.transAxes, ha="center", color="#34495e")
    fig.savefig(path, dpi=120)
    fig.clear()


def main():
    root = Path("outputs/colorization")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, _, loader = load_test_models_and_loader("data", root, device)
    print(f"Ranking {len(loader.dataset)} test images on {device}", flush=True)
    errors = rank_test_images(models["finetune"], loader, device)
    print(f"Mean fine-tuned MAE {sum(errors) / len(errors):.8f}")
    out = root / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    for group, indices in select_examples(errors).items():
        path = out / f"{group}.png"
        save_grid(group, indices, loader.dataset, models, device, path)
        print(path, indices)


if __name__ == "__main__":
    main()
