"""CLI for reproducible training, inference, and analysis."""
from __future__ import annotations
import argparse
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
os.environ.setdefault("TORCH_HOME", str(Path(".cache/torch").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")
import yaml
from src.training.tuner import tune


def config_from(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def evaluate(checkpoint_path, data_dir, output_dir):
    from torch.utils.data import DataLoader
    from sklearn.metrics import classification_report
    from src.data.dataset import CUBDataset, _collate_fn
    from src.data.transforms import get_test_transforms
    from src.evaluation.metrics import evaluate_model, plot_confusion_matrix
    from src.training.workflow import load_checkpoint, load_splits, save_json
    model, checkpoint, device = load_checkpoint(checkpoint_path)
    _, raw = load_splits(data_dir)
    data = checkpoint["config"]["data"]
    dataset = CUBDataset(raw, get_test_transforms(data["img_size"]), "test", checkpoint["label_to_idx"])
    loader = DataLoader(dataset, batch_size=data["batch_size"], num_workers=data.get("num_workers", 0), collate_fn=_collate_fn)
    result = evaluate_model(model, loader, device, checkpoint["idx_to_label"])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {k: result[k] for k in ("accuracy", "precision", "recall", "f1")}
    metrics.update(test_images=len(raw), classes=len(checkpoint["label_to_idx"]), split="official_test")
    save_json(out / "metrics.json", metrics)
    save_json(out / "predictions.json", {"file_names": list(raw["file_name"]),
              "predictions": result["all_preds"], "labels": result["all_labels"]})
    save_json(out / "per_class_accuracy.json", result["per_class_accuracy"])
    plot_confusion_matrix(result["all_labels"], result["all_preds"], checkpoint["idx_to_label"], str(out / "confusion_matrix.png"))
    names = [str(checkpoint["idx_to_label"][i]) for i in range(len(checkpoint["idx_to_label"]))]
    report = classification_report(result["all_labels"], result["all_preds"], labels=list(range(len(names))), target_names=names, zero_division=0)
    (out / "classification_report.txt").write_text(report, encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def gradcam(checkpoint_path, data_dir, output_dir):
    from torch.utils.data import DataLoader
    from src.data.dataset import CUBDataset, _collate_fn
    from src.data.transforms import get_test_transforms
    from src.training.workflow import load_checkpoint, load_splits
    from src.visualization.gradcam import run_gradcam_analysis
    model, checkpoint, device = load_checkpoint(checkpoint_path)
    _, raw = load_splits(data_dir)
    data = checkpoint["config"]["data"]
    dataset = CUBDataset(raw, get_test_transforms(data["img_size"]), "test", checkpoint["label_to_idx"])
    loader = DataLoader(dataset, batch_size=32, collate_fn=_collate_fn)
    if checkpoint["config"]["model"]["model_type"] == "scratch":
        layer = model.encoder.features[-1]
    elif hasattr(model.backbone, "layer4"):
        layer = model.backbone.layer4[-1]
    else:
        layer = model.backbone.features[-1]
    run_gradcam_analysis(model, loader, device, layer, checkpoint["idx_to_label"], output_dir, 3, 3)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "tune", "eda", "evaluate", "gradcam", "predict"):
        p = sub.add_parser(command)
        tasks = ["classification"]
        if command in ("train", "predict", "evaluate"):
            tasks.append("caption")
        if command in ("train", "predict"):
            tasks.append("colorization")
        p.add_argument("--task", choices=tasks, default="classification")
        p.add_argument("--data-dir", default="data")
        p.add_argument("--output-dir")
        if command in ("train", "tune"):
            p.add_argument("--config", required=True)
        if command in ("evaluate", "gradcam", "predict"):
            p.add_argument("--checkpoint", required=command == "gradcam")
        if command == "tune":
            p.add_argument("--method", choices=["grid", "random", "both"], default="both")
        if command == "predict":
            p.add_argument("--image", required=True)
            p.add_argument("--method", choices=["greedy", "beam", "both"], default="both",
                           help="Caption decoding method (default: both)")
            p.add_argument("--beam-size", type=int, default=5)
            p.add_argument("--max-length", type=int, default=30, help="Maximum caption decoding steps")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = "outputs/captioning" if args.task == "caption" else f"outputs/{args.command}"
        if args.task == "caption" and args.command == "evaluate":
            args.output_dir += "/evaluation"
        if args.task == "colorization" and args.command == "predict":
            args.output_dir = "outputs/colorization/predictions"
    if args.task == "caption":
        if args.command == "evaluate":
            from src.evaluation.captioning import evaluate_captioning
            evaluate_captioning(args.checkpoint or "outputs/captioning/best_model.pt",
                                args.data_dir, Path(args.output_dir))
            return
        if args.command == "predict":
            from src.generate_captions import predict_caption
            from src.utils import save_json
            checkpoint = args.checkpoint or "outputs/captioning/best_model.pt"
            try:
                result = predict_caption(args.image, checkpoint, args.method, args.beam_size, args.max_length)
            except (ValueError, OSError) as error:
                parser.error(str(error))
            save_json(Path(args.output_dir) / "prediction.json", result)
            print(json.dumps(result, indent=2))
            return
        from src.training.captioning import train_captioning
        train_captioning(config_from(args.config), args.data_dir, args.output_dir)
        return
    if args.task == "colorization":
        if args.command == "predict":
            from src.evaluation.colorization import predict_colorization
            checkpoint = args.checkpoint or "outputs/colorization/finetune/best_model.pt"
            try:
                path = predict_colorization(args.image, checkpoint, args.output_dir)
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                parser.error(str(error))
            print(f"Saved {path.resolve()}")
            return
        from src.training.colorization import train_colorization
        train_colorization(config_from(args.config), args.data_dir, args.output_dir)
        return
    if args.command in ("predict", "evaluate") and not args.checkpoint:
        parser.error("--checkpoint is required for classification predictions and evaluation")
    from src.training.workflow import load_splits, train_run, save_json, seed_everything
    seed_everything(42)
    if args.command in ("train", "tune"):
        config = config_from(args.config)
        raw, _ = load_splits(args.data_dir)
        if args.command == "train":
            train_run(config, raw, args.output_dir)
        else:
            tune(config, raw, args.output_dir, args.method)
    elif args.command == "eda":
        from src.data.eda import run_full_eda
        from src.data.audit import audit_data, save_cleaning_manifest
        train, test = load_splits(args.data_dir, clean=False)
        result = run_full_eda(train, test, args.output_dir)
        save_json(Path(args.output_dir) / "summary.json", result)
        audit = audit_data(train, test, args.output_dir)
        save_cleaning_manifest(audit, args.data_dir, args.output_dir)
    elif args.command == "evaluate":
        evaluate(args.checkpoint, args.data_dir, args.output_dir)
    elif args.command == "gradcam":
        gradcam(args.checkpoint, args.data_dir, args.output_dir)
    elif args.command == "predict":
        import torch
        from PIL import Image
        from src.training.workflow import load_checkpoint
        from src.data.transforms import get_test_transforms
        model, checkpoint, device = load_checkpoint(args.checkpoint)
        image = get_test_transforms(checkpoint["config"]["data"]["img_size"])(Image.open(args.image).convert("RGB"))
        with torch.no_grad():
            probs = model(image.unsqueeze(0).to(device)).softmax(1)[0]
        values, indices = probs.topk(min(5, len(probs)))
        predictions = [{"label": checkpoint["idx_to_label"][i], "probability": value}
                       for i, value in zip(indices.tolist(), values.tolist())]
        save_json(Path(args.output_dir) / "prediction.json", predictions)
        print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
