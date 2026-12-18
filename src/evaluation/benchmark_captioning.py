"""Run python -m src.evaluation.benchmark_captioning after caption evaluation."""
import hashlib
import json
from pathlib import Path

import torch
from matplotlib.figure import Figure

from src.data.captions import clean_captions
from src.data.dataset import load_splits
from src.data.transforms import get_eval_crop
from src.evaluation.captioning import score_predictions


MODELS = {
    "blip": ("Salesforce/blip-image-captioning-base",
             "82a37760796d32b1411fe092ab5d4e227313294b",
             "d6638651a5526cc2ede56f2b5104d6851b0755816d220e5e046870430180c767"),
    "vit_gpt2": ("nlpconnect/vit-gpt2-image-captioning",
                 "dc68f91c06a1ba6f15268e5b9c13ae7a7c514084",
                 "2605a69b760d0b218c3b5d2069ba070d28f279a16ce4bc87bf019b75a91553e6"),
}
LABELS = {"beam": "Our LSTM", "blip": "BLIP base", "vit_gpt2": "ViT-GPT2"}


def model_files(key):
    from huggingface_hub import snapshot_download

    repo, revision, digest = MODELS[key]
    folder = Path(".cache/captioning") / key
    files = ["config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "pytorch_model.bin"]
    files.extend(["vocab.txt"] if key == "blip" else ["vocab.json", "merges.txt"])
    if not all((folder / f).is_file() for f in files):
        snapshot_download(repo, revision=revision, local_dir=folder, allow_patterns=files)
    with (folder / "pytorch_model.bin").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected weights for {repo}")
    return folder


def checked_rows(test, predictions):
    """Verify the saved beam captions are paired with the same images and references."""
    names = list(test["file_name"])
    if len(names) != len(predictions) or len(set(names)) != len(names):
        raise ValueError("Incomplete or duplicated test images")
    rows = []
    for i, (name, desc, row) in enumerate(zip(names, test["description"], predictions, strict=True)):
        if (i != row["index"] or name != row["file_name"] or
                clean_captions(desc) != row["references"]):
            raise ValueError(f"Step 11 image or references differ at test index {i}")
        rows.append({field: row[field] for field in ("index", "file_name", "references", "beam")})
    return rows


@torch.inference_mode()
def caption_images(key, test, device, batch_size=16):
    from transformers import (AutoTokenizer, BlipForConditionalGeneration, BlipImageProcessor,
                              ViTImageProcessor, VisionEncoderDecoderModel)

    folder = model_files(key)
    model_class, processor_class = ((BlipForConditionalGeneration, BlipImageProcessor)
                                    if key == "blip" else (VisionEncoderDecoderModel, ViTImageProcessor))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model_class.from_pretrained(folder, dtype=dtype, local_files_only=True).eval().to(device)
    processor = processor_class.from_pretrained(folder, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    crop = get_eval_crop(224)
    captions = []
    for start in range(0, len(test), batch_size):
        batch = test[start:start + batch_size]
        images = [crop(image.convert("RGB")) for image in batch["image"]]
        pixels = processor(images=images, return_tensors="pt").pixel_values.to(device, dtype)
        tokens = model.generate(pixel_values=pixels, num_beams=5, do_sample=False,
                                max_new_tokens=30, length_penalty=0.0)
        texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
        if len(texts) != len(images) or any(not text.strip() for text in texts):
            raise ValueError(f"Missing {key} caption in batch starting at {start}")
        captions.extend(text.strip() for text in texts)
        if start == 0 or len(captions) % 512 == 0 or len(captions) == len(test):
            print(f"{key}: {len(captions)}/{len(test)} images", flush=True)
    return captions


def plot(results, path):
    fig = Figure(figsize=(11, 7), facecolor="#f5f8fa")
    fig.text(.05, .92, "Bird captioning on CUB-200-2011", fontsize=20, weight="bold")
    fig.text(.05, .865, f"{results[0]['images']:,} images   /   10 references per image   /   5 beams per model")
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=.06, right=.96, top=.75, bottom=.15, wspace=.28, hspace=.6)
    metrics = [("bleu_1", "BLEU-1"), ("bleu_4", "BLEU-4"), ("rouge_l", "ROUGE-L"),
               ("meteor", "METEOR"), ("cider", "CIDEr"), ("unique_captions", "Distinct captions")]
    for ax, (key, title) in zip(axes.flat, metrics):
        values = [row[key] for row in results]
        bars = ax.bar([LABELS[row["method"]] for row in results], values,
                      color=["#087566", "#4167a5", "#b36132"], width=.65)
        ax.bar_label(bars, labels=[f"{v:,}" if key == "unique_captions" else f"{v:.3f}"
                                   for v in values], padding=3)
        ax.set_title(title, weight="bold")
        ax.set_ylim(0, max(values) * 1.25 or 1)
        ax.spines[:].set_visible(False)
        ax.set_facecolor("none")
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, labelsize=9)
    fig.text(.05, .05, "Each chart has its own scale. Distinct captions measure variety, independent of correctness.",
             color="#47596b")
    fig.savefig(path, dpi=150)


def main():
    root = Path("outputs/captioning")
    out = root / "benchmarking"
    _, test = load_splits("data")
    previous = json.loads((root / "evaluation/predictions.json").read_text(encoding="utf-8"))
    rows = checked_rows(test, previous)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for key in MODELS:
        captions = caption_images(key, test, device)
        for row, caption in zip(rows, captions, strict=True):
            row[key] = caption
    results = score_predictions(rows, out, [(name, 5) for name in LABELS])
    plot(results, out / "comparison.png")


if __name__ == "__main__":
    main()
