"""Compare completed searches and retrain each winner before test evaluation."""
import argparse
import csv
import json
import logging
from pathlib import Path

from src.cli import config_from, evaluate
from src.utils import save_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare_searches(root, model, split):
    results = {}
    for method in ("grid", "random"):
        folder = root / f"{method}_search" / model
        with (folder / "tuning_results.csv").open(encoding="utf-8") as stream:
            trials = list(csv.DictReader(stream))
        for index, trial in enumerate(trials):
            run = folder / f"{method}_{index:02d}"
            summary = read(run / "run_summary.json")
            if (read(run / "splits.json") != split or summary["epochs"] != 10
                    or trial["method"] != method or float(trial["score"]) != summary["best_val_accuracy"]):
                raise ValueError(f"Inconsistent trial: {run}")
        if len(trials) != 4:
            raise ValueError(f"Expected four trials in {folder}")
        best = max(trials, key=lambda row: float(row["score"]))
        results[method] = {
            "trials": len(trials), "epochs_per_trial": 10,
            "seconds": sum(float(row["seconds"]) for row in trials),
            "best_val_accuracy": float(best["score"]),
            "lr": float(best["param_lr"]), "weight_decay": float(best["param_weight_decay"]),
            "batch_size": int(best["param_batch_size"]),
        }
    return results


def main():
    from src.training.workflow import load_splits, train_run
    from src.data.dataset import split_training_data
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tuned"))
    out = parser.parse_args().output_dir
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = Path("outputs")
    baselines = {"scratch": root / "mix001", "resnet18": root / "resnet18_50"}
    split = read(baselines["scratch"] / "splits.json")
    comparisons = {name: compare_searches(root, name, split) for name in baselines}
    raw, _ = load_splits("data")
    selected = {}
    for name, baseline in baselines.items():
        method = max(comparisons[name], key=lambda key: comparisons[name][key]["best_val_accuracy"])
        best = comparisons[name][method]
        config = config_from(root / f"{method}_search" / name / "search.yaml")
        config["training"].update(lr=best["lr"], weight_decay=best["weight_decay"])
        config["data"]["batch_size"] = best["batch_size"]
        config["tracking"]["experiment_name"] = "full_tuned"
        run = out / name
        train, val, labels = split_training_data(raw, config)
        files = list(raw["file_name"])
        if (read(baseline / "splits.json") != split or labels != split["label_to_idx"]
                or [files[i] for i in train] != split["train_files"]
                or [files[i] for i in val] != split["val_files"]):
            raise ValueError(f"Dataset differs from the baseline for {name}")
        if (run / "run_summary.json").exists():
            if read(run / "config.json") != config or read(run / "splits.json") != split:
                raise ValueError("Existing results differ. Use a new --output-dir.")
            result = read(run / "run_summary.json")
        else:
            result = train_run(config, raw, run, export_encoder=False)
        prior = read(baseline / "run_summary.json")["best_val_accuracy"]
        score = result["best_val_accuracy"]
        winner = run if score > prior else baseline
        selected[name] = dict(search=method, previous_val=prior, tuned_val=score,
                              checkpoint=str(winner / "best_model.pt"))
        save_json(out / "selection.json", selected)

    save_json(out / "search_comparison.json", comparisons)
    from src.visualization.plots import plot_model_comparison
    scores = {}
    for name, choice in selected.items():
        metrics = evaluate(choice["checkpoint"], "data", out / name / "selected_evaluation")
        scores[name] = {k: metrics[k] for k in ("accuracy", "precision", "recall", "f1")}
    plot_model_comparison(scores, str(out / "model_comparison.png"))


if __name__ == "__main__":
    main()
