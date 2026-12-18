"""Run python -m src.evaluation.benchmark_colorization from the repository root."""
import csv
import hashlib
import sys
from pathlib import Path

import torch
from matplotlib.figure import Figure
from skimage.color import lab2rgb
from torch.nn import functional as F

from src.evaluation.colorization import compare, load_test_models_and_loader


REVISION = "4f6009ed1495b1300231ebeb41cc4015557ddef7"
SOURCE = "https://github.com/richzhang/colorization"
WEIGHTS = {
    "eccv16": ("colorization_release_v2-9b330a0b.pth",
               "9b330a0bae53f4ded77b1e23defbf78beaa09c10ebc4c4999e8e4f4a160b93f9"),
    "siggraph17": ("siggraph17-df00044c.pth",
                   "df00044c0a4d7c3edcecf6f75437ce346a66e7a42612d9b968e1a7e17dbc6f66"),
}
LABELS = {"grayscale": "Grayscale", "decoder": "Frozen encoder", "finetune": "Fine-tuned",
          "eccv16": "Zhang et al. (ECCV 2016)", "siggraph17": "Zhang et al. (SIGGRAPH 2017)"}


def cached_file(name, url, digest):
    path = Path(".cache/colorization") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Invalid SHA256 for {path}")
    return path


def lightness(gray):
    """CIELAB L* for neutral sRGB. All three input channels are identical."""
    x = gray[:, :1]
    y = torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    return torch.where(y > 0.008856, 116 * y ** (1 / 3) - 16, 903.292 * y)


class LabColorizer(torch.nn.Module):
    """Adapt the authors' automatic, no-hint inference to our RGB test batches."""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, gray):
        resized = F.interpolate(gray[:, :1], size=(256, 256), mode="bicubic",
                                align_corners=False, antialias=True).clamp(0, 1)
        ab = self.network(lightness(resized))
        ab = F.interpolate(ab, size=gray.shape[-2:], mode="bilinear", align_corners=False)
        lab = torch.cat((lightness(gray), ab), dim=1).movedim(1, -1)
        rgb = lab2rgb(lab.cpu().numpy())
        return torch.from_numpy(rgb).movedim(-1, 1).to(gray.device)


def published_models(device):
    archive = cached_file("models.zip", f"https://codeload.github.com/richzhang/colorization/zip/{REVISION}",
                          "5988aa85125e1021c63ee35c4e6a3dffa8f0babff52f2633d86254b435d27ae3")
    sys.path.insert(0, str(archive.resolve() / f"colorization-{REVISION}"))
    try:
        from colorizers import eccv16, siggraph17
    finally:
        sys.path.pop(0)
    models = {}
    for key, factory in (("eccv16", eccv16), ("siggraph17", siggraph17)):
        filename, digest = WEIGHTS[key]
        weights = cached_file(filename, f"https://colorizers.s3.us-east-2.amazonaws.com/{filename}", digest)
        network = factory(pretrained=False)
        network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        models[key] = LabColorizer(network).eval().to(device, memory_format=torch.channels_last)
    return models


def save_results(scores, count, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "test_images", "mae", "psnr_db", "ssim", "source"])
        for name, metrics in scores.items():
            source = f"{SOURCE}/tree/{REVISION}" if name in WEIGHTS else "project"
            writer.writerow([name, count, metrics["mae"], metrics["psnr_db"], metrics["ssim"], source])

    fig = Figure(figsize=(10, 4.8), facecolor="#f5f7fa")
    fig.text(.05, .87, "Bird colorization on CUB-200-2011", weight="bold", fontsize=19)
    fig.text(.05, .79, f"{count:,} test images   /   Same grayscale inputs   /   224 × 224 RGB evaluation")
    columns = [("mae", "MAE ↓", min, 5), ("psnr_db", "PSNR (dB) ↑", max, 2),
               ("ssim", "SSIM ↑", max, 5)]
    fig.text(.05, .67, "Model", weight="bold")
    for i, name in enumerate(scores):
        fig.text(.05, .57 - .1 * i, LABELS[name], weight="bold" if name == "finetune" else "normal")
    for j, (key, title, best, digits) in enumerate(columns):
        x = .52 + j * .18
        fig.text(x, .67, title, ha="center", weight="bold")
        optimum = best(row[key] for row in scores.values())
        for i, row in enumerate(scores.values()):
            win = row[key] == optimum
            fig.text(x, .57 - .1 * i, f"{row[key]:.{digits}f}", ha="center",
                     weight="bold" if win else "normal", color="#00735e" if win else "#293749")
    fig.text(.05, .055, "Green marks the best score. Both published models ran locally without color hints.",
             fontsize=10, color="#465569")
    fig.savefig(out / "comparison.png", dpi=150)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path("outputs/colorization")
    references = published_models(device)
    models, _, loader = load_test_models_and_loader("data", root, device)
    print(f"Benchmarking {len(loader.dataset)} images on {device}", flush=True)
    scores = compare({**models, **references}, loader, device)
    save_results(scores, len(loader.dataset), root / "benchmarking")
    for name, metrics in scores.items():
        print(name, metrics)


if __name__ == "__main__":
    main()
