"""Run with python -m src.visualization.compare_gradcam after run_tuned.py."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from src.data.transforms import get_test_transforms
from src.visualization.gradcam import GradCAM, _unnormalize, plt
from src.utils import save_json


MODELS = {"scratch": "Scratch CNN", "resnet18": "ResNet-18"}
GROUPS = {
    (True, True): ("both_correct", "Both models correct"),
    (False, True): ("resnet_only", "Only ResNet-18 correct"),
    (True, False): ("scratch_only", "Only the scratch CNN correct"),
    (False, False): ("both_wrong", "Both models incorrect"),
}


def sample_groups(results):
    first, second = (results[key] for key in MODELS)
    if first["labels"] != second["labels"] or first["file_names"] != second["file_names"]:
        raise ValueError("The two evaluations must use the same ordered test images and labels")
    groups = {key: [] for key in GROUPS}
    for i, truth in enumerate(first["labels"]):
        key = (first["predictions"][i] == truth, second["predictions"][i] == truth)
        groups[key].append(i)
    rng = random.Random(42)
    used = set()
    for key, indices in groups.items():
        rng.shuffle(indices)
        chosen = []
        for i in indices:
            label = first["labels"][i]
            if label not in used:
                chosen.append(i)
                used.add(label)
            if len(chosen) == 3:
                break
        if len(chosen) < 3:
            raise ValueError(f"Too few distinct species for {key}")
        yield key, len(indices), chosen


def plot_group(path, title, rows, images, maps):
    fig, axes = plt.subplots(3, 3, figsize=(11, 12), layout="constrained")
    fig.suptitle(title, fontsize=19, weight="bold")
    for axes_row, row in zip(axes, rows):
        i = row["index"]
        for ax in axes_row:
            ax.imshow(_unnormalize(images[i]))
            ax.axis("off")
        axes_row[0].set_title("Actual species\n" + row["species"])
        for ax, (key, name) in zip(axes_row[1:], MODELS.items()):
            heat = maps[key, i]
            prediction = row[key]
            status = "correct" if prediction == row["species"] else "wrong"
            ax.set_title(f"{name}  ·  {status}\n{prediction}",
                         color="#116749" if status == "correct" else "#a12f23")
            ax.imshow(heat, cmap="inferno", vmin=0, vmax=1, alpha=0.68 * heat)
            if heat.max() == 0:
                ax.text(.5, .05, "No positive activation", transform=ax.transAxes,
                        ha="center", color="white", backgroundcolor="black")
    fig.supxlabel("Yellow marks the strongest support for each prediction. Each overlay has its own scale.",
                  fontsize=11)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    from src.training.workflow import load_checkpoint, load_splits
    root = Path("outputs/tuned")
    out = Path("outputs/gradcam")
    selection = json.loads((root / "selection.json").read_text())
    results = {name: json.loads((root / name / "selected_evaluation" / "predictions.json")
                                .read_text(encoding="utf-8")) for name in MODELS}
    _, test = load_splits("data")
    groups = list(sample_groups(results))
    samples = {i: test[i] for _, _, indices in groups for i in indices}
    transform = get_test_transforms(224)
    images = {i: transform(s["image"].convert("RGB")) for i, s in samples.items()}
    rows = {i: dict(index=i, file=s["file_name"], species=s["label"]) for i, s in samples.items()}
    maps = {}
    for name in MODELS:
        model, checkpoint, device = load_checkpoint(selection[name]["checkpoint"])
        if checkpoint["config"]["data"]["img_size"] != 224:
            raise ValueError("Expected 224px test transforms for both models")
        layer = model.encoder.features[-1] if name == "scratch" else model.backbone.layer4[-1]
        cam = GradCAM(model, layer)
        try:
            for i, image in images.items():
                x = image.unsqueeze(0).to(device)
                with torch.no_grad():
                    pred = model(x).argmax(1).item()
                saved = results[name]
                if (saved["file_names"][i] != rows[i]["file"] or pred != saved["predictions"][i]
                        or checkpoint["idx_to_label"][saved["labels"][i]] != rows[i]["species"]):
                    raise ValueError(f"Prediction or data mismatch for {name} at index {i}")
                heat = cam.generate(x, pred)
                if not np.isfinite(heat).all() or heat.shape != image.shape[-2:]:
                    raise ValueError(f"Invalid heatmap for {name} at index {i}")
                maps[name, i] = heat
                rows[i][name] = checkpoint["idx_to_label"][pred]
        finally:
            cam.remove_hooks()
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key, count, indices in groups:
        slug, title = GROUPS[key]
        examples = [rows[i] for i in indices]
        plot_group(out / f"{slug}.png", title, examples, images, maps)
        summary[slug] = {"test_count": count, "examples": examples}
    save_json(out / "examples.json", summary)
    print(f"{len(maps)} maps, {sum(h.max() == 0 for h in maps.values())} without positive activation")


if __name__ == "__main__":
    main()
