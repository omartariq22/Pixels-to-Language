"""Grid and random search using the same training function and validation split."""
import copy
import itertools
import math
import random
from pathlib import Path

import yaml


def tune(config, raw, output_dir, method="both"):
    import pandas as pd
    from src.training.workflow import train_run, save_json
    from src.visualization.plots import plot_tuning_results
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # run_tuned.py needs the original settings to retrain the winning trial.
    (out / "search.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    search = config["tuning"]
    rng = random.Random(config.get("seed", 42))
    trials = []
    if method in ("grid", "both"):
        grid = search["grid"]
        trials += [("grid", dict(zip(grid, combo))) for combo in itertools.product(*grid.values())]
    if method in ("random", "both"):
        rand = search["random"]
        for _ in range(rand["n_iter"]):
            params = {"batch_size": rng.choice(rand["batch_size"])}
            for key in ("lr", "weight_decay"):
                low, high = rand[key]
                params[key] = 10 ** rng.uniform(math.log10(low), math.log10(high))
            trials.append(("random", params))
    rows = []
    for index, (name, params) in enumerate(trials):
        trial = copy.deepcopy(config)
        trial["data"]["batch_size"] = params["batch_size"]
        trial["training"].update(lr=params["lr"], weight_decay=params["weight_decay"], num_epochs=search["tuning_epochs"])
        result = train_run(trial, raw, out / f"{name}_{index:02d}", export_encoder=False)
        rows.append({"method": name, "score": result["best_val_accuracy"], "seconds": result["seconds"],
                     "checkpoint": result["checkpoint"], **{f"param_{k}": v for k, v in params.items()}})
        pd.DataFrame(rows).to_csv(out / "tuning_results.csv", index=False)
    frame = pd.DataFrame(rows)
    plot_tuning_results(frame, str(out / "tuning_results.png"))
    comparison = {name: {"trials": len(group), "best_val_accuracy": float(group.score.max()),
                        "seconds": float(group.seconds.sum())} for name, group in frame.groupby("method")}
    save_json(out / "comparison.json", comparison)
    best = max(rows, key=lambda row: row["score"])
    save_json(out / "best_parameters.json", {k.removeprefix("param_"): v for k, v in best.items() if k.startswith("param_")})
    return rows
