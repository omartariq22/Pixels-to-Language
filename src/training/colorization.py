"""Train the RGB decoder or fine-tune it with the final two encoder stages."""
import json
import math
import time
from pathlib import Path

import mlflow
import torch
from matplotlib.figure import Figure

from src.data.dataset import load_splits
from src.data.tasks import make_task_loaders, colorization_batch
from src.models.colorization import ColorizationModel
from src.models.shared_encoder import SHA256
from src.training.colorization_loss import ColorizationLoss
from src.training.workflow import seed_everything
from src.utils import save_json


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for gray, rgb in loader:
            gray = gray.to(device, memory_format=torch.channels_last)
            rgb = rgb.to(device, memory_format=torch.channels_last)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda" and training):
                loss = criterion(model(gray), rgb)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite colorization loss")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * len(gray)
    return total / len(loader.dataset)


@torch.no_grad()
def preview(model, samples, device, path, epoch):
    gray, rgb = samples
    predicted = model.eval()(gray.to(device)).cpu()
    fig = Figure(figsize=(8, 10.5), layout="constrained")
    fig.suptitle(f"Validation images   /   Epoch {epoch}", weight="bold")
    axes = fig.subplots(len(gray), 3)
    for column, (title, batch) in enumerate(zip(
            ("Grayscale input", "Predicted color", "Original color"), (gray, predicted, rgb))):
        axes[0, column].set_title(title)
        for ax, image in zip(axes[:, column], batch):
            ax.imshow(image.permute(1, 2, 0).numpy())
            ax.axis("off")
    fig.savefig(path, dpi=120)
    fig.clear()


def train_colorization(config, data_dir, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "best_model.pt").exists():
        raise FileExistsError("Choose a fresh --output-dir to preserve the existing checkpoint")
    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = make_task_loaders(*load_splits(data_dir), config)[0]["colorization"]
    train, val = loaders["train"], loaders["val"]
    splits = {"train_indices": train.dataset.indices, "val_indices": val.dataset.indices}
    cfg = config["training"]
    checkpoint = cfg.get("decoder_checkpoint")
    model = ColorizationModel(fine_tune=bool(checkpoint))
    if checkpoint:
        previous = Path(checkpoint)
        if json.loads(previous.with_name("splits.json").read_text()) != splits:
            raise ValueError("Fine-tuning requires the same training and validation images")
        saved = torch.load(previous, map_location="cpu", weights_only=True)
        if saved["encoder_sha256"] != SHA256:
            raise ValueError("Decoder was trained with a different shared encoder")
        model.load_state_dict(saved["model_state_dict"])
        print(f"Starting from decoder epoch {saved['epoch']} (val={saved['val_loss']:.6f})")
        del saved
    save_json(out / "splits.json", splits)
    samples = colorization_batch([val.dataset[i * len(val.dataset) // 4] for i in range(4)])
    model.to(device, memory_format=torch.channels_last)
    criterion = ColorizationLoss().to(device)
    groups = [{"params": model.decoder.parameters(), "lr": cfg["lr"]}]
    if checkpoint:
        groups.append({"params": [p for p in model.encoder.parameters() if p.requires_grad],
                       "lr": cfg["encoder_lr"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["num_epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, best_epoch = math.inf, 0
    history = []
    Path("outputs").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///outputs/mlflow.db")
    mlflow.set_experiment("colorization")
    with mlflow.start_run(run_name="finetune_layer3_layer4" if checkpoint else "frozen_encoder"):
        mlflow.log_params({**cfg, **config["data"], "seed": config["seed"], "encoder": SHA256,
                           "optimizer": "AdamW", "scheduler": "cosine", "loss": "0.8 L1 + 0.2 (1-SSIM)"})
        print(f"{device}: {len(train.dataset)} training, {len(val.dataset)} validation images", flush=True)
        for epoch in range(1, cfg["num_epochs"] + 1):
            start = time.monotonic()
            train_loss = run_epoch(model, train, criterion, device, optimizer, scaler)
            val_loss = run_epoch(model, val, criterion, device)
            metrics = {"train_loss": train_loss, "val_loss": val_loss, "lr": scheduler.get_last_lr()[0]}
            if checkpoint:
                metrics["encoder_lr"] = scheduler.get_last_lr()[1]
            mlflow.log_metrics(metrics, step=epoch)
            history.append({"epoch": epoch, **metrics})
            save_json(out / "training_history.json", history)
            if val_loss < best:
                best, best_epoch = val_loss, epoch
                torch.save({"epoch": epoch, "val_loss": best, "config": config,
                            "encoder_sha256": SHA256, "model_state_dict": model.state_dict()},
                           out / "best_model.pt")
                preview(model, samples, device, out / "best_predictions.png", epoch)
            if epoch == 1:
                preview(model, samples, device, out / "first_predictions.png", epoch)
            print(f"Epoch {epoch}: train={train_loss:.5f} val={val_loss:.5f} "
                  f"best={best:.5f} at {best_epoch} ({time.monotonic()-start:.1f}s)", flush=True)
            scheduler.step()
            if epoch - best_epoch >= cfg["patience"]:
                break

        fig = Figure(figsize=(8, 4.5), layout="constrained")
        ax = fig.subplots()
        for key, label in [("train_loss", "Training"), ("val_loss", "Validation")]:
            ax.plot(range(1, len(history)+1), [row[key] for row in history], label=label)
        ax.scatter(best_epoch, best, label=f"Best validation at epoch {best_epoch}", color="black")
        ax.set(xlabel="Epoch", ylabel="Combined loss",
               title="Colorization fine-tuning" if checkpoint else "Colorization decoder")
        ax.legend()
        fig.savefig(out / "training_curves.png", dpi=150)
        save_json(out / "run_summary.json", {"best_epoch": best_epoch, "best_val_loss": best,
                                             "epochs": len(history), "device": str(device)})
        mlflow.log_metric("best_val_loss", best)
        mlflow.set_tag("checkpoint", str((out / "best_model.pt").resolve()))
        for file in ("training_curves.png", "best_predictions.png", "splits.json"):
            mlflow.log_artifact(str(out / file))
