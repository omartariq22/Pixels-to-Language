"""Training module for bird image classification."""

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from torchvision.transforms import v2

logger = logging.getLogger(__name__)


class Trainer:
    """Train a classifier and save the best validation checkpoint."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        device: str = "cuda",
        experiment_name: str = "classification",
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.scaler = torch.amp.GradScaler("cuda", enabled=str(device).startswith("cuda"))
        self.experiment_name = experiment_name

        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        self.train_criterion = nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.0))
        self.mix = None
        if config.get("mix_probability", 0):
            self.mix = v2.RandomApply([v2.RandomChoice([
                v2.MixUp(alpha=config["mixup_alpha"], num_classes=config["num_classes"]),
                v2.CutMix(alpha=config["cutmix_alpha"], num_classes=config["num_classes"]),
            ])], p=config["mix_probability"])

        # Optimizer
        self.optimizer = self._build_optimizer()

        # Learning rate scheduler
        self.patience = config.get("patience", 5)
        self.scheduler = self._build_scheduler()

        # Save the first epoch even when accuracy is zero.
        self.best_val_accuracy: float = -1.0
        self.epochs_without_improvement: int = 0

        # Training history
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
            "learning_rate": [],
        }


    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Create the optimizer specified in config."""
        optimizer_name = self.config.get("optimizer", "adam").lower()
        lr = self.config.get("lr", 1e-3)
        weight_decay = self.config.get("weight_decay", 1e-4)

        if optimizer_name == "sgd":
            momentum = self.config.get("momentum", 0.9)
            return SGD(
                self.model.parameters(),
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )
        elif optimizer_name in ("adam", "adamw"):
            optimizer = AdamW if optimizer_name == "adamw" else Adam
            return optimizer(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(
                f"Unsupported optimizer '{optimizer_name}'. Choose 'adam', 'adamw' or 'sgd'."
            )

    def _build_scheduler(self) -> Optional[Any]:
        """Create the learning rate scheduler specified in config."""
        scheduler_name = self.config.get("scheduler", "step").lower()
        step_size = self.config.get("step_size", 10)
        gamma = self.config.get("gamma", 0.1)

        if scheduler_name == "step":
            return StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_name == "cosine":
            # T_max defaults to the number of epochs if not specified
            t_max = self.config.get("t_max", 50)
            return CosineAnnealingLR(self.optimizer, T_max=t_max)
        elif scheduler_name == "plateau":
            return ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=gamma,
                patience=max(1, self.patience // 2),
            )
        elif scheduler_name == "none":
            return None
        else:
            raise ValueError(
                f"Unsupported scheduler '{scheduler_name}'. "
                "Choose 'step', 'cosine', 'plateau', or 'none'."
            )


    def train(self, num_epochs: int) -> Dict[str, List[float]]:
        """Run the full training loop with validation and MLflow logging."""
        mlflow.set_experiment(self.experiment_name)

        with mlflow.start_run(nested=mlflow.active_run() is not None):
            # Log hyperparameters
            mlflow.log_params(
                {
                    "optimizer": self.config.get("optimizer", "adam"),
                    "scheduler": self.config.get("scheduler", "step"),
                    "lr": self.config.get("lr", 1e-3),
                    "batch_size": self.config.get("batch_size", 32),
                    "weight_decay": self.config.get("weight_decay", 1e-4),
                    "momentum": self.config.get("momentum", 0.9),
                    "step_size": self.config.get("step_size", 10),
                    "gamma": self.config.get("gamma", 0.1),
                    "patience": self.patience,
                    "num_epochs": num_epochs,
                }
            )

            for epoch in range(1, num_epochs + 1):
                self.current_epoch = epoch
                epoch_start = time.time()

                # Train & validate
                train_loss, train_acc = self._train_epoch()
                val_loss, val_acc = self._validate()

                # Current learning rate
                current_lr = self.optimizer.param_groups[0]["lr"]

                # Record history
                self.history["train_loss"].append(train_loss)
                self.history["train_accuracy"].append(train_acc)
                self.history["val_loss"].append(val_loss)
                self.history["val_accuracy"].append(val_acc)
                self.history["learning_rate"].append(current_lr)

                # MLflow per-epoch logging
                mlflow.log_metrics(
                    {
                        "train_loss": train_loss,
                        "train_accuracy": train_acc,
                        "val_loss": val_loss,
                        "val_accuracy": val_acc,
                        "learning_rate": current_lr,
                    },
                    step=epoch,
                )

                elapsed = time.time() - epoch_start
                logger.info(
                    f"Epoch {epoch}/{num_epochs} — "
                    f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
                    f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
                    f"lr={current_lr:.2e}  ({elapsed:.1f}s)"
                )

                # Step the scheduler
                if self.scheduler is not None:
                    if isinstance(self.scheduler, ReduceLROnPlateau):
                        self.scheduler.step(val_acc)
                    else:
                        self.scheduler.step()

                # Early stopping check
                if val_acc > self.best_val_accuracy:
                    self.best_val_accuracy = val_acc
                    self.epochs_without_improvement = 0
                    self.save_checkpoint(self.config.get("checkpoint_path", "outputs/best_model.pth"))
                    logger.info(
                        f"  ↑ New best val accuracy: {val_acc:.4f} — checkpoint saved."
                    )
                else:
                    self.epochs_without_improvement += 1
                    if self.epochs_without_improvement >= self.patience:
                        logger.info(
                            f"Early stopping triggered after {epoch} epochs "
                            f"(no improvement for {self.patience} epochs)."
                        )
                        break

            # Log best val accuracy
            mlflow.log_metric("best_val_accuracy", self.best_val_accuracy)

        return self.history

    def _train_epoch(self) -> Tuple[float, float]:
        """Execute a single training epoch."""
        self.model.train()
        for module in self.model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, batch in enumerate(self.train_loader):
            images, labels = batch[:2]
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            if self.mix is not None:
                images, labels = self.mix(images, labels)
            with torch.autocast(device_type="cuda", enabled=str(self.device).startswith("cuda")):
                outputs = self.model(images)
                loss = self.train_criterion(outputs, labels)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(dim=1)
            total += labels.size(0)
            # Give fractional credit for the predicted class on mixed examples.
            if labels.ndim == 2:
                correct += labels.gather(1, predicted[:, None]).sum().item()
            else:
                correct += predicted.eq(labels).sum().item()
            if (batch_idx + 1) % 50 == 0:
                logger.info("Training batch %d/%d, loss %.4f, accuracy %.4f", batch_idx + 1,
                            len(self.train_loader), running_loss / total, correct / total)

        avg_loss = running_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def _validate(self) -> Tuple[float, float]:
        """Run a validation pass over the validation set."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch in self.val_loader:
            images, labels = batch[:2]
            images = images.to(self.device)
            labels = labels.to(self.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(dim=1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = running_loss / total
        accuracy = correct / total
        return avg_loss, accuracy


    def save_checkpoint(self, path: str) -> None:
        """Save a training checkpoint to disk."""
        checkpoint = {
            "epoch": getattr(self, "current_epoch", 0),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "best_val_accuracy": self.best_val_accuracy,
            "epochs_without_improvement": self.epochs_without_improvement,
            "history": self.history,
            "config": self.config,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str) -> None:
        """Restore training state from a checkpoint."""
        if not Path(path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler is not None and checkpoint["scheduler_state_dict"] is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.best_val_accuracy = checkpoint.get("best_val_accuracy", 0.0)
        self.epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)
        self.history = checkpoint.get("history", self.history)

        logger.info(
            f"Checkpoint loaded from {path} "
            f"(best_val_accuracy={self.best_val_accuracy:.4f})"
        )
