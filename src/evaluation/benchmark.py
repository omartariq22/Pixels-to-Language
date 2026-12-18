"""Compare selected CUB classifiers with published test accuracies."""
import csv
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(root):
    reference = read(root / "benchmarks/references.json")
    tuned = root / "outputs/tuned"
    selection = read(tuned / "selection.json")
    rows = []
    test_order = None
    for ref in reference["results"]:
        key = ref["group"]
        run = (root / selection[key]["checkpoint"].replace("\\", "/")).parent
        evaluation = tuned / key / "selected_evaluation"
        metrics = read(evaluation / "metrics.json")
        data = read(evaluation / "predictions.json")
        config = read(run / "config.json")
        splits = read(run / "splits.json")
        count = reference["test_images"]
        if (metrics["split"] != "official_test" or metrics["classes"] != reference["classes"]
                or metrics["test_images"] != count or len(set(data["file_names"])) != count
                or any(len(data[k]) != count for k in ("file_names", "predictions", "labels"))):
            raise ValueError(f"Unexpected test split for {key}")
        order = (data["file_names"], data["labels"], splits["label_to_idx"])
        if test_order is not None and order != test_order:
            raise ValueError("The selected classifiers used different images or label mappings")
        test_order = order
        correct = sum(a == b for a, b in zip(data["predictions"], data["labels"]))
        if abs(correct / count - metrics["accuracy"]) > 1e-9:
            raise ValueError(f"Saved predictions disagree with accuracy for {key}")
        accuracy = 100 * correct / count
        rows.append(dict(
            dataset=reference["dataset"], test_images=count, metric=reference["metric"],
            project_model="Residual CNN" if key == "scratch" else "ResNet-18",
            initialization=ref["initialization"], project_train_images=len(splits["train_files"]),
            project_crop_px=config["data"]["img_size"], project_epochs=read(run / "run_summary.json")["epochs"],
            project_correct=correct, project_accuracy_pct=round(accuracy, 2),
            published_model=ref["model"], published_accuracy_pct=ref["accuracy_pct"],
            project_minus_published_pp=round(accuracy - ref["accuracy_pct"], 2),
            published_train_split=reference["train_split"], published_settings=ref["settings"],
            source=reference["paper"], table=reference["location"], url=reference["url"],
        ))
    return rows


def plot(rows, path):
    fig = Figure(figsize=(11, 5.6))
    ax = fig.add_axes([.27, .26, .69, .54])
    fig.text(.045, .90, "Bird species classification on CUB-200-2011", fontsize=20, weight="bold")
    fig.text(.045, .835, "Test accuracy across 200 species and 5,794 images", fontsize=12)
    for i, row in enumerate(rows):
        for offset, source, color in [(0, "project", "#09695d"), (1, "published", "#425e91")]:
            y = 3 * i + offset
            score = row[f"{source}_accuracy_pct"]
            ax.barh(y, score, height=.68, color=color)
            ax.text(score + 1.2, y, f"{score:.2f}%" if not offset else f"{score:.1f}%",
                    va="center", weight="bold", fontsize=12)
            ax.text(-2, y, f"{source.title()}  /  {row[source + '_model']}", ha="right", va="center")
        ax.text(-32, 3 * i - .69, row["initialization"] + " initialization", weight="bold", fontsize=12)
    ax.set(xlim=(0, 100), ylim=(4.65, -1.15), yticks=[])
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce3e8")
    ax.spines[:].set_visible(False)
    fig.text(.045, .125, "Project training used 4,800 images. The paper lists a 5,994-image training split and longer schedules.", fontsize=10)
    fig.text(.045, .065, "Published results from Cao and Wu, Rethinking Self-Supervised Learning: Small is Beautiful, Table 9.", fontsize=10)
    fig.savefig(path, dpi=160)


def main():
    rows = compare(ROOT)
    out = ROOT / "outputs/benchmarking"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, out / "accuracy_comparison.png")


if __name__ == "__main__":
    main()
