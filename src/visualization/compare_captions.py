"""Show generated descriptions beside the original CUB image and human references."""
from textwrap import wrap

from matplotlib.figure import Figure


def plot_captions(test, examples, group, path):
    titles = {"best": "Highest mean CIDEr", "worst": "Lowest mean CIDEr",
              "random": "Random sample outside the two extremes"}
    cards = []
    for row in examples:
        lines = []
        for label, key in (("Greedy", "greedy"), ("Beam", "beam")):
            lines.append((f"{label}   /   {row[key + '_cider']:.3f}", wrap(row[key], 67)))
        for i, caption in enumerate(row["references"][:2], 1):
            lines.append((f"Human {i}", wrap(caption, 67)))
        height = max(2.35, .52 + sum(.11 + .20 * len(text) for _, text in lines))
        cards.append((row, lines, height))

    height = 1.1 + sum(card[2] for card in cards)
    fig = Figure(figsize=(11, height), facecolor="#f4f7fa")
    fig.text(.035, 1 - .40 / height, f"Bird captions   /   {titles[group]}", fontsize=17,
             weight="bold", color="#16344a")
    fig.text(.035, 1 - .72 / height, "Scores use all 10 human captions. Higher CIDEr means closer agreement.",
             fontsize=10, color="#47596b")
    top = .95
    for row, lines, size in cards:
        sample = test[row["index"]]
        if sample["file_name"] != row["file_name"]:
            raise ValueError("Mismatched image and caption")
        ax = fig.add_axes([.03, 1 - (top + size - .22) / height, .215, (size - .32) / height])
        ax.imshow(sample["image"].convert("RGB"))
        ax.axis("off")
        y = top + .20
        fig.text(.27, 1 - y / height, f"Test image {row['index']}   /   {sample['label']}",
                 fontsize=11, weight="bold", color="#16344a")
        y += .32
        for label, text in lines:
            color = "#07695e" if label.startswith(("Greedy", "Beam")) else "#56687b"
            fig.text(.27, 1 - y / height, label, fontsize=9, weight="bold", color=color)
            for line in text:
                fig.text(.425, 1 - y / height, line, fontsize=10, color="#172e40")
                y += .20
            y += .11
        top += size
    fig.savefig(path, dpi=125)
    fig.clear()
