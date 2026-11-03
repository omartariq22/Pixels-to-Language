"""Grad-CAM visualization for bird classification models."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Gradient-weighted Class Activation Mapping."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer

        # Storage for hooked tensors
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        # Register hooks
        self._forward_hook = target_layer.register_forward_hook(self._hook_activations)
        self._backward_hook = None


    def _hook_activations(
        self,
        module: torch.nn.Module,
        input: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """Capture forward activations from the target layer."""
        self._activations = output.detach()
        if output.requires_grad:
            output.register_hook(lambda gradient: setattr(self, "_gradients", gradient.detach()))



    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Generate a Grad-CAM heatmap for the given input."""
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor.detach().requires_grad_(True))

        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        # Zero existing gradients and backward pass on target class score
        self.model.zero_grad()
        target_score = output[0, class_idx]
        target_score.backward()

        # Compute Grad-CAM weights: global-average-pool the gradients
        gradients = self._gradients  # (1, C, h, w)
        activations = self._activations  # (1, C, h, w)

        if gradients is None or activations is None:
            raise RuntimeError(
                "Hooks did not capture activations/gradients. "
                "Ensure the target layer is part of the forward graph."
            )

        weights = gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam

    def visualize(
        self,
        image: Image.Image,
        heatmap: np.ndarray,
        output_path: str,
        title: str = "",
        alpha: float = 0.5,
    ) -> None:
        """Overlay a Grad-CAM heatmap on the original image and save."""
        # Resize heatmap to match original image
        img_array = np.array(image.convert("RGB"))
        h, w = img_array.shape[:2]

        # Use PIL for resizing heatmap to image dimensions
        heatmap_resized = np.array(
            Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
                (w, h), Image.BILINEAR
            )
        ) / 255.0

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original image
        axes[0].imshow(img_array)
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        # Heatmap only
        axes[1].imshow(heatmap_resized, cmap="jet")
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis("off")

        # Overlay
        axes[2].imshow(img_array)
        axes[2].imshow(heatmap_resized, cmap="jet", alpha=alpha)
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        if title:
            fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.tight_layout()

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def remove_hooks(self) -> None:
        """Remove registered forward and backward hooks."""
        self._forward_hook.remove()
        if self._backward_hook is not None:
            self._backward_hook.remove()

    def __del__(self) -> None:
        """Cleanup hooks when the object is garbage collected."""
        try:
            self.remove_hooks()
        except Exception:
            pass


def _unnormalize(
    tensor: torch.Tensor,
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Reverse ImageNet normalization and convert to a uint8 numpy array."""
    img = tensor.cpu().clone()
    for c, m, s in zip(range(3), mean, std):
        img[c] = img[c] * s + m
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


def run_gradcam_analysis(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
    target_layer: torch.nn.Module,
    idx_to_label: Dict[int, str],
    output_dir: str,
    n_correct: int = 5,
    n_incorrect: int = 5,
) -> None:
    """Run Grad-CAM on correctly and incorrectly classified samples."""
    os.makedirs(output_dir, exist_ok=True)

    model.eval()
    gradcam = GradCAM(model, target_layer)

    correct_samples: List[Tuple[torch.Tensor, int, int]] = []  # (img, true, pred)
    incorrect_samples: List[Tuple[torch.Tensor, int, int]] = []

    print("Collecting correct and incorrect predictions ...")
    with torch.no_grad():
        for batch in data_loader:
            images, labels = batch[:2]
            images_dev = images.to(device)
            outputs = model(images_dev)
            preds = outputs.argmax(dim=1)

            for i in range(images.size(0)):
                true_label = int(labels[i].item())
                pred_label = int(preds[i].item())

                if pred_label == true_label and len(correct_samples) < n_correct:
                    correct_samples.append((images[i], true_label, pred_label))
                elif pred_label != true_label and len(incorrect_samples) < n_incorrect:
                    incorrect_samples.append((images[i], true_label, pred_label))

                if (
                    len(correct_samples) >= n_correct
                    and len(incorrect_samples) >= n_incorrect
                ):
                    break
            if (
                len(correct_samples) >= n_correct
                and len(incorrect_samples) >= n_incorrect
            ):
                break

    print(
        f"Collected {len(correct_samples)} correct, "
        f"{len(incorrect_samples)} incorrect samples."
    )

    all_samples = [("correct", s) for s in correct_samples] + [
        ("incorrect", s) for s in incorrect_samples
    ]

    # Generate individual Grad-CAM images
    saved_paths: List[Tuple[str, str]] = []  # (category, path)
    for idx, (category, (img_tensor, true_idx, pred_idx)) in enumerate(all_samples):
        input_tensor = img_tensor.unsqueeze(0).to(device)
        input_tensor.requires_grad_(True)

        heatmap = gradcam.generate(input_tensor, class_idx=pred_idx)

        pil_image = Image.fromarray(_unnormalize(img_tensor))

        true_name = idx_to_label.get(true_idx, str(true_idx))
        pred_name = idx_to_label.get(pred_idx, str(pred_idx))
        title = (
            f"[{category.upper()}] Pred: {pred_name} | True: {true_name}"
        )

        fname = f"{category}_{idx:03d}.png"
        fpath = os.path.join(output_dir, fname)
        gradcam.visualize(pil_image, heatmap, fpath, title=title)
        saved_paths.append((category, fpath))
        print(f"  Saved: {fname}")

    # Build summary grid
    _create_summary_grid(saved_paths, output_dir)

    gradcam.remove_hooks()
    print(f"Grad-CAM analysis complete. Results saved to {output_dir}")


def _create_summary_grid(
    saved_paths: List[Tuple[str, str]], output_dir: str
) -> None:
    """Create a summary grid image from individual Grad-CAM visualizations."""
    if not saved_paths:
        return

    n_images = len(saved_paths)
    n_cols = min(n_images, 3)
    n_rows = (n_images + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(7 * n_cols, 6 * n_rows)
    )
    if n_images == 1:
        axes = np.array([axes])
    axes = np.atleast_1d(axes).flatten()

    for idx, (category, fpath) in enumerate(saved_paths):
        img = Image.open(fpath)
        axes[idx].imshow(np.array(img))
        axes[idx].set_title(
            category.upper(),
            color="green" if category == "correct" else "red",
            fontweight="bold",
        )
        axes[idx].axis("off")

    for idx in range(n_images, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Grad-CAM Summary", fontsize=16, fontweight="bold")
    fig.tight_layout()

    grid_path = os.path.join(output_dir, "gradcam_summary.png")
    fig.savefig(grid_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Summary grid saved to {grid_path}")
