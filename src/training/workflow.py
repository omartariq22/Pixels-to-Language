"""Reproducible classification experiments for training and tuning."""
from __future__ import annotations

import copy
import logging
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import torch

from src.data.dataset import load_splits, make_loaders
from src.utils import save_json
from src.models.classifier import get_model
from src.training.trainer import Trainer
from src.visualization.plots import plot_training_history


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_run(config, raw, output_dir, *, export_encoder=True):
    config = copy.deepcopy(config)
    seed_everything(config.get("seed", 42))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, val, mapping = make_loaders(raw, config, out)
    if config["model"].get("num_classes", len(mapping)) != len(mapping):
        raise ValueError("Configured class count differs from training labels")
    config["model"]["num_classes"] = len(mapping)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(config["model"])
    params = {**config["training"], "batch_size": config["data"]["batch_size"],
              "num_classes": len(mapping),
              "t_max": config["training"]["num_epochs"], "checkpoint_path": str(out / "best_model.pt")}
    Path("outputs").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///outputs/mlflow.db")
    experiment = config.get("tracking", {}).get("experiment_name", "milestone1")
    mlflow.set_experiment(experiment)
    start = time.perf_counter()
    with mlflow.start_run(run_name=out.name):
        mlflow.log_dict(config, "config.json")
        mlflow.log_params({"model_type": config["model"]["model_type"],
                           "architecture": config["model"].get("model_name", "resnet18") if config["model"]["model_type"] == "transfer" else "custom_cnn",
                           "seed": config.get("seed", 42), "device": device,
                           "torch_version": torch.__version__,
                           "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
                           "train_images": len(train.dataset), "val_images": len(val.dataset)})
        trainer = Trainer(model, train, val, params, device, experiment)
        trainer.train(config["training"]["num_epochs"])
        checkpoint = torch.load(out / "best_model.pt", map_location="cpu", weights_only=False)
        checkpoint.update(config=config, label_to_idx=mapping,
                          idx_to_label={v: k for k, v in mapping.items()},
                          val_acc=trainer.best_val_accuracy)
        torch.save(checkpoint, out / "best_model.pt")
        if export_encoder:
            model.load_state_dict(checkpoint["model_state_dict"])
            encoder = model.get_encoder()
            torch.save({"state_dict": encoder.state_dict(), "model_config": config["model"],
                        "img_size": config["data"]["img_size"], "feature_dim": encoder.get_feature_dim()},
                       out / "encoder.pt")
        history = trainer.history
        history["train_acc"] = history["train_accuracy"]
        history["val_acc"] = history["val_accuracy"]
        save_json(out / "training_history.json", history)
        save_json(out / "config.json", config)
        plot_training_history(history, str(out / "training_curves.png"))
        result = {"best_val_accuracy": trainer.best_val_accuracy,
                  "seconds": time.perf_counter() - start, "epochs": len(history["train_loss"]),
                  "checkpoint": str(out / "best_model.pt"), "device": device,
                  "torch_version": torch.__version__,
                  "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU"}
        save_json(out / "run_summary.json", result)
        mlflow.log_metrics({"best_val_accuracy": result["best_val_accuracy"], "seconds": result["seconds"]})
        mlflow.log_artifact(str(out / "training_curves.png"))
        mlflow.log_artifact(str(out / "splits.json"))
        mlflow.set_tag("checkpoint", str((out / "best_model.pt").resolve()))
    logging.info("Completed %s: %s", out, result)
    return result


def load_checkpoint(path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_config = {**checkpoint["config"]["model"], "pretrained": False}
    model = get_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint, device
