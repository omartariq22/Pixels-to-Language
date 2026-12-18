"""Compare grayscale and both validation-selected models on the official test split."""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import rgb_to_grayscale, to_pil_image, to_tensor

from src.data.dataset import load_splits
from src.data.tasks import make_task_loaders
from src.models.colorization import ColorizationModel
from src.training.colorization_loss import ColorizationLoss


@torch.inference_mode()
def predict_colorization(image_path, checkpoint, output_dir):
    """Fit the full photo into the model input and restore its original framing."""
    with Image.open(image_path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    scale = 224 / max(rgb.size)
    width, height = (max(1, round(side * scale)) for side in rgb.size)
    pixels = to_tensor(rgb.resize((width, height), Image.Resampling.LANCZOS))
    gray = rgb_to_grayscale(pixels, num_output_channels=3).unsqueeze(0)
    left, top = (224 - width) // 2, (224 - height) // 2
    # Extend edge pixels rather than introducing black bars around the bird.
    padding = (left, 224 - width - left, top, 224 - height - top)
    gray = torch.nn.functional.pad(gray, padding, mode="replicate")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ColorizationModel()
    model.load_state_dict(saved["model_state_dict"])
    prediction = model.to(device).eval()(gray.to(device))[0].cpu()
    path = Path(output_dir) / f"{Path(image_path).stem}_colorized.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    unpadded = prediction[:, top:top + height, left:left + width]
    to_pil_image(unpadded).resize(rgb.size, Image.Resampling.LANCZOS).save(path)
    return path


@torch.inference_mode()
def compare(models, loader, device):
    criterion = ColorizationLoss().to(device)
    totals = {name: torch.zeros(3, device=device, dtype=torch.float64)
              for name in ("grayscale", *models)}
    count = 0
    for gray, target in loader:
        gray = gray.to(device, memory_format=torch.channels_last)
        target = target.to(device, memory_format=torch.channels_last)
        count += len(target)
        for name in totals:
            prediction = gray if name == "grayscale" else models[name](gray)
            error = prediction - target
            # Compute PSNR per image before averaging. RGB values are in [0, 1].
            mse = error.square().mean(dim=(1, 2, 3))
            psnr = -10 * mse.log10()
            totals[name] += torch.stack((error.abs().mean() * len(target), psnr.sum(),
                                         criterion.ssim(prediction, target) * len(target)))
    if not count or count != len(loader.dataset):
        raise ValueError("Expected one complete pass over the test split")
    return {name: dict(zip(("mae", "psnr_db", "ssim"), (values / count).tolist()))
            for name, values in totals.items()}


def load_test_models_and_loader(data_dir, root, device):
    models, epochs = {}, {"grayscale": None}
    for name in ("decoder", "finetune"):
        saved = torch.load(root / name / "best_model.pt", map_location="cpu", weights_only=True)
        model = ColorizationModel()
        model.load_state_dict(saved["model_state_dict"])
        models[name] = model.eval().to(device, memory_format=torch.channels_last)
        epochs[name] = saved["epoch"]
    loader = make_task_loaders(*load_splits(data_dir), saved["config"])[0]["colorization"]["test"]
    return models, epochs, loader


def evaluate_colorization(data_dir, root):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, epochs, loader = load_test_models_and_loader(data_dir, root, device)
    print(f"Evaluating {len(loader.dataset)} test images on {device}", flush=True)
    results = compare(models, loader, device)
    output = root / "evaluation" / "comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "epoch", "test_images",
                                                    "mae", "psnr_db", "ssim"])
        writer.writeheader()
        for name, metrics in results.items():
            writer.writerow(dict(model=name, epoch=epochs[name], test_images=len(loader.dataset),
                                 **metrics))
            print(name, metrics)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, default=Path("outputs/colorization"))
    args = parser.parse_args()
    evaluate_colorization(args.data_dir, args.root)
