"""Download and cache the CUB-200-2011 dataset from Hugging Face.

Run this script first::

    python download_data.py

The dataset will be saved to ``data/`` for fast local loading by the
training and evaluation pipelines.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))

import argparse
import json
import urllib.request


def fetch_parquet():
    """Download public dataset shards without requiring the ML dependencies."""
    for split in ("train", "test"):
        repository = f"Multimodal-Fatima/CUB_{split}"
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repository}/tree/main?recursive=true", timeout=60) as response:
            files = json.load(response)
        for item in files:
            if not item["path"].endswith(".parquet"):
                continue
            target = Path("data/parquet") / split / Path(item["path"]).name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size == item["size"]:
                continue
            partial = target.with_suffix(".partial")
            print(f"Downloading {split}/{target.name} ({item['size'] / 1e6:.1f} MB)", flush=True)
            with urllib.request.urlopen(f"https://huggingface.co/datasets/{repository}/resolve/main/{item['path']}?download=true", timeout=120) as response, partial.open("wb") as output:
                downloaded = 0
                while chunk := response.read(4 * 1024 * 1024):
                    output.write(chunk)
                    downloaded += len(chunk)
                    if downloaded % (40 * 1024 * 1024) < len(chunk):
                        print(f"  {downloaded / 1e6:.0f} MB", flush=True)
            if partial.stat().st_size != item["size"]:
                raise IOError(f"Incomplete download: {partial}")
            partial.replace(target)


def main() -> None:
    """Download train and test splits and persist them to disk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefetch-only", action="store_true")
    args = parser.parse_args()
    if not args.prefetch_only and all((Path("data") / f"cub_{split}" / "state.json").exists() for split in ("train", "test")):
        print("Both dataset splits are already saved in data/.")
        return
    fetch_parquet()
    if args.prefetch_only:
        return
    from datasets import load_dataset
    print("=" * 60)
    print("  CUB-200-2011 Dataset Downloader")
    print("=" * 60)

    print("\n[1/4] Downloading CUB-200-2011 training set ...")
    train = load_dataset("parquet", data_files=sorted(str(p) for p in Path("data/parquet/train").glob("*.parquet")), split="train")
    print(f"       Training set: {len(train)} images")

    print("[2/4] Downloading CUB-200-2011 test set ...")
    test = load_dataset("parquet", data_files=sorted(str(p) for p in Path("data/parquet/test").glob("*.parquet")), split="train")
    print(f"       Test set: {len(test)} images")

    # Save to local directory for faster loading
    os.makedirs("data", exist_ok=True)

    print("[3/4] Saving training set to data/cub_train ...")
    train.save_to_disk("data/cub_train")

    print("[4/4] Saving test set to data/cub_test ...")
    test.save_to_disk("data/cub_test")

    print("\n" + "=" * 60)
    print("  Dataset downloaded and saved to data/")
    print("  You can now run: python -m src.cli eda --data-dir data/")
    print("=" * 60)


if __name__ == "__main__":
    main()
