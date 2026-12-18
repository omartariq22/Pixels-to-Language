"""Compare greedy decoding and beam search against every CUB test caption."""
import csv
import math
import random
import shutil
from collections import Counter

import torch
from torch.utils.data import DataLoader

from src.data.captions import tokenize
from src.data.dataset import CUBDataset, load_splits
from src.data.transforms import get_test_transforms
from src.generate_captions import decode
from src.training.captioning import load_caption_model
from src.utils import save_json


def caption_examples(samples):
    images, _, references = zip(*samples)
    return torch.stack(images), references


@torch.inference_mode()
def generate(test, checkpoint):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = load_caption_model(checkpoint, device)
    dataset = CUBDataset(test, get_test_transforms(224), "test")
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=caption_examples)
    names = list(test["file_name"])
    rows = []
    for images, references in loader:
        features = model.encoder(images.to(device))
        greedy = decode(model.decoder, features, vocab, beam_size=1)
        beam = decode(model.decoder, features, vocab, beam_size=5)
        for refs, first, second in zip(references, greedy, beam, strict=True):
            index = len(rows)
            rows.append(dict(index=index, file_name=names[index], references=refs,
                             greedy=first, beam=second))
        if len(rows) % 1024 == 0 or len(rows) == len(dataset):
            print(f"Generated both captions for {len(rows)}/{len(dataset)} images", flush=True)
    return rows


def score_predictions(rows, out, methods=(("greedy", 1), ("beam", 5))):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge

    if not shutil.which("java"):
        raise RuntimeError("METEOR requires Java on PATH")
    if len(rows) < 2 or len({r["file_name"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct test images for corpus scoring")
    references = {i: [" ".join(tokenize(c)) for c in r["references"]] for i, r in enumerate(rows)}
    if any(len(refs) != 10 or not all(refs) for refs in references.values()):
        raise ValueError("Expected ten nonempty CUB references per image")
    meteor = Meteor()
    results = []
    for method, width in methods:
        predictions = {i: [" ".join(tokenize(r[method]))] for i, r in enumerate(rows)}
        counts = Counter(text[0] for text in predictions.values())
        if "" in counts:
            raise ValueError(f"Empty {method} prediction")
        bleu, _ = Bleu(4).compute_score(references, predictions, verbose=0)
        rouge, _ = Rouge().compute_score(references, predictions)
        meteor_score, _ = meteor.compute_score(references, predictions)
        cider, per_image = Cider().compute_score(references, predictions)
        metrics = dict(bleu_1=bleu[0], bleu_4=bleu[3], rouge_l=rouge, meteor=meteor_score, cider=cider)
        if not all(math.isfinite(x) for x in metrics.values()):
            raise ValueError(f"Non-finite scores for {method}")
        for row, score in zip(rows, per_image, strict=True):
            row[f"{method}_cider"] = float(score)
        result = dict(method=method, beam_size=width, images=len(rows), **metrics,
                      unique_captions=len(counts), most_common_count=max(counts.values()))
        results.append(result)
        print(result, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    save_json(out / "predictions.json", rows)
    return results


def select_examples(rows, count=4, seed=42):
    """Rank images by mean CIDEr so neither decoding method chooses the examples alone."""
    if count < 1 or len(rows) < 3 * count:
        raise ValueError("Not enough images for three distinct groups")
    ranked = sorted(rows, key=lambda r: (r["greedy_cider"] + r["beam_cider"]) / 2)
    return {"best": ranked[-count:][::-1], "worst": ranked[:count],
            "random": random.Random(seed).sample(ranked[count:-count], count)}


def save_examples(test, rows, out):
    from src.visualization.compare_captions import plot_captions

    for group, examples in select_examples(rows).items():
        plot_captions(test, examples, group, out / f"{group}.png")


def evaluate_captioning(checkpoint, data_dir, out):
    _, test = load_splits(data_dir)
    rows = generate(test, checkpoint)
    if len(rows) != len(test):
        raise ValueError("Incomplete test predictions")
    score_predictions(rows, out)
    save_examples(test, rows, out)
