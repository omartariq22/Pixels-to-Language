"""Train the caption decoder with teacher forcing and token-weighted validation."""
from pathlib import Path

import mlflow
import torch
from matplotlib.figure import Figure
from torch.nn import functional as F

from src.data.dataset import load_splits
from src.data.tasks import make_task_loaders
from src.models.captioning import CaptionModel
from src.models.shared_encoder import SHA256
from src.training.workflow import seed_everything
from src.utils import save_json


def run_epoch(model, loader, device, pad_id, optimizer=None, gradient_clip=5.0):
    training = optimizer is not None
    model.train(training)
    total_loss, token_count = 0.0, 0
    with torch.set_grad_enabled(training):
        for images, captions in loader:
            count = (captions[:, 1:] != pad_id).sum().item()
            captions = captions.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, _ = model(images.to(device), captions)
            loss = F.cross_entropy(logits.flatten(0, 1), captions[:, 1:].reshape(-1),
                                   ignore_index=pad_id)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite caption loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), gradient_clip,
                                              error_if_nonfinite=True)
                optimizer.step()
            total_loss += loss.item() * count
            token_count += count
    return total_loss / token_count


def load_caption_model(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["encoder_sha256"] != SHA256:
        raise ValueError("Caption checkpoint requires a different frozen encoder")
    model = CaptionModel(saved["vocabulary"], **saved["config"]["model"])
    model.decoder.load_state_dict(saved["decoder_state_dict"])
    return model.to(device).eval(), saved["vocabulary"]


def train_captioning(config, data_dir, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "best_model.pt"
    if checkpoint.exists():
        raise FileExistsError("Choose a fresh --output-dir to preserve the existing checkpoint")
    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, _, vocab = make_task_loaders(*load_splits(data_dir), config)
    train, val = loaders["captioning"]["train"], loaders["captioning"]["val"]
    save_json(out / "splits.json", {"train_indices": train.dataset.indices,
                                   "val_indices": val.dataset.indices})
    model = CaptionModel(vocab, **config["model"]).to(device)
    cfg = config["training"]
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    history = []
    best, best_epoch = float("inf"), 0
    print(f"{device}: {len(train.dataset)} train, {len(val.dataset)} validation, "
          f"{len(vocab)} vocabulary entries", flush=True)
    Path("outputs").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///outputs/mlflow.db")
    mlflow.set_experiment("captioning")
    with mlflow.start_run(run_name="frozen_resnet18_attention_lstm"):
        mlflow.log_params({**cfg, **config["model"], **config["data"], "seed": config["seed"],
                           "encoder": SHA256, "optimizer": "AdamW", "loss": "cross_entropy",
                           "vocab_size": len(vocab), "validation_reference": "first"})
        for epoch in range(1, cfg["num_epochs"] + 1):
            train_loss = run_epoch(model, train, device, vocab["<pad>"], optimizer, cfg["gradient_clip"])
            val_loss = run_epoch(model, val, device, vocab["<pad>"])
            metrics = {"train_loss": train_loss, "val_loss": val_loss}
            mlflow.log_metrics(metrics, step=epoch)
            history.append({"epoch": epoch, **metrics})
            save_json(out / "training_history.json", history)
            if val_loss < best:
                best, best_epoch = val_loss, epoch
                torch.save({"epoch": epoch, "val_loss": best, "config": config,
                            "encoder_sha256": SHA256, "vocabulary": vocab,
                            "decoder_state_dict": model.decoder.state_dict()}, checkpoint)
            print(f"Epoch {epoch}: train={train_loss:.5f} val={val_loss:.5f} "
                  f"best={best:.5f} at {best_epoch}", flush=True)
            if epoch - best_epoch >= cfg["patience"]:
                break

        restored, saved_vocab = load_caption_model(checkpoint, device)
        verified = run_epoch(restored, val, device, saved_vocab["<pad>"])
        if abs(verified - best) > 1e-5:
            raise ValueError("Reloaded caption checkpoint did not reproduce validation loss")
        save_json(out / "run_summary.json", {"epochs": len(history), "best_epoch": best_epoch,
                  "best_val_loss": best, "reloaded_val_loss": verified, "device": str(device),
                  "train_images": len(train.dataset), "val_images": len(val.dataset)})
        fig = Figure(figsize=(8, 4.5), layout="constrained")
        ax = fig.subplots()
        for key, label in (("train_loss", "Training"), ("val_loss", "Validation")):
            ax.plot(range(1, len(history) + 1), [row[key] for row in history], label=label)
        ax.scatter(best_epoch, best, label=f"Best validation at epoch {best_epoch}", color="black")
        ax.set(xlabel="Epoch", ylabel="Cross-entropy per token", title="Bird captioning")
        ax.legend()
        fig.savefig(out / "training_curves.png", dpi=150)
        mlflow.log_metrics({"best_val_loss": best, "best_epoch": best_epoch})
        mlflow.set_tag("checkpoint", str(checkpoint.resolve()))
        for name in ("training_curves.png", "run_summary.json", "splits.json"):
            mlflow.log_artifact(str(out / name))
