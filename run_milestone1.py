"""Run EDA, baselines, equal-budget searches, selected model, and final evaluation.

Every completed stage is reused on restart. Use a fresh --output-dir to rerun.
"""
import argparse
import copy
import json
import logging
from pathlib import Path

def main():
    from src.cli import config_from, evaluate, gradcam, tune
    from src.training.workflow import load_splits, save_json, seed_everything, train_run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config", default="configs/milestone1.yaml")
    parser.add_argument("--output-dir", default="outputs/milestone1")
    args = parser.parse_args()
    seed_everything(42)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log", encoding="utf-8")], force=True)
    config = config_from(args.config)
    train, test = load_splits(args.data_dir, clean=False)
    from src.data.eda import run_full_eda
    from src.data.audit import audit_data, save_cleaning_manifest
    if not (out / "eda/audit.json").exists():
        save_json(out / "eda/summary.json", run_full_eda(train, test, str(out / "eda"), config["data"]["img_size"]))
        audit_data(train, test, out / "eda")
    audit = json.loads((out / "eda/audit.json").read_text(encoding="utf-8"))
    save_cleaning_manifest(audit, args.data_dir, out)
    train, test = load_splits(args.data_dir)
    configs = {"scratch": config}
    transfer = config_from(Path(__file__).parent / "configs" / "cls_transfer.yaml")
    # Keep the common image and split settings, but use the transfer training budget.
    transfer["seed"] = config.get("seed", 42)
    transfer["data"] = copy.deepcopy(config["data"])
    configs["transfer"] = transfer
    for name, settings in configs.items():
        if not (out / name / "run_summary.json").exists():
            train_run(settings, train, out / name)
    if not (out / "tuning/best_parameters.json").exists():
        tune(config, train, out / "tuning")
    best = json.loads((out / "tuning/best_parameters.json").read_text())
    tuned = copy.deepcopy(config)
    tuned["data"]["batch_size"] = best.pop("batch_size")
    tuned["training"].update(best)
    if not (out / "scratch_tuned/run_summary.json").exists():
        train_run(tuned, train, out / "scratch_tuned")
    scores = {}
    for name in ("scratch", "transfer", "scratch_tuned"):
        checkpoint = str(out / name / "best_model.pt")
        metrics_path = out / name / "evaluation/metrics.json"
        if metrics_path.exists():
            scores[name] = json.loads(metrics_path.read_text())
        else:
            scores[name] = evaluate(checkpoint, args.data_dir, str(metrics_path.parent))
        if not (out / name / "gradcam/gradcam_summary.png").exists():
            gradcam(checkpoint, args.data_dir, str(out / name / "gradcam"))
    save_json(out / "scores.json", scores)
    # Select on validation, not the displayed test scores.
    validation = {name: json.loads((out / name / "run_summary.json").read_text())["best_val_accuracy"] for name in scores}
    save_json(out / "selection.json", {"criterion": "validation_accuracy", "validation_scores": validation,
                                       "selected": max(validation, key=validation.get)})
    from src.evaluation.report import write_report
    write_report(out)
    print("Milestone 1 completed. Scores:", scores, flush=True)


if __name__ == "__main__":
    main()
