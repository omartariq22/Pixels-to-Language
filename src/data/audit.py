"""Content duplicates, decoding checks, and conservative text-noise audit."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from src.data.captions import clean_captions
from src.utils import save_json


def audit_data(train, test, output_dir):
    hashes = {}
    duplicates, corrupted, anomalies = [], [], []
    words = Counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cleaned = out / "cleaned_captions.jsonl"
    with cleaned.open("w", encoding="utf-8") as handle:
        for split, dataset in (("train", train), ("test", test)):
            for index in range(len(dataset)):
                try:
                    row = dataset[index]
                    image = row["image"].convert("RGB")
                    image.load()
                    digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                    name = row.get("file_name", str(index))
                    identity = {"split": split, "index": index, "file_name": name}
                    if digest in hashes:
                        duplicates.append({"first": hashes[digest], "repeat": identity})
                    else:
                        hashes[digest] = identity
                    caps = clean_captions(row.get("description"))
                    reasons = []
                    if len(caps) != 10:
                        reasons.append(f"caption_count={len(caps)}")
                    if len(caps) != len(set(caps)):
                        reasons.append("repeated_caption_within_image")
                    if any(len(c.split()) < 3 or len(c.split()) > 60 for c in caps):
                        reasons.append("unusual_caption_length")
                    if any(any(ord(c) > 127 for c in caption) for caption in caps):
                        reasons.append("non_ascii_text_review")
                    if reasons:
                        anomalies.append({**identity, "reasons": reasons, "captions": caps})
                    if split == "train":
                        for caption in caps:
                            words.update(re.findall(r"[a-z]+(?:'[a-z]+)?", caption.lower()))
                    handle.write(json.dumps({**identity, "captions": caps}, ensure_ascii=False) + "\n")
                except (OSError, ValueError) as error:
                    corrupted.append({"split": split, "index": index, "error": str(error)})
    result = {"content_duplicates": duplicates, "corrupted": corrupted,
              "caption_anomalies": anomalies,
              "rare_training_words_for_manual_typo_review": [word for word, count in words.items() if count == 1],
              "cleaning_policy": "NFKC normalization, split lines, strip and collapse whitespace; preserve spelling and case. No automatic typo correction or deduplication."}
    save_json(out / "audit.json", result)
    return result


def save_cleaning_manifest(audit, data_dir, output_dir=None):
    """Exclude repeated training copies; keep the official test split intact."""
    if audit["corrupted"]:
        raise ValueError("Review the corrupted-image entries in audit.json before training")
    excluded = [pair["repeat"]["file_name"] for pair in audit["content_duplicates"]
                if pair["first"]["split"] == "train" and pair["repeat"]["split"] == "train"]
    manifest = {
        "excluded_training_files": excluded,
        "reason": "Keep one copy of each exact duplicate training image before train/validation splitting. Official test is unchanged.",
    }
    save_json(Path(data_dir) / "cleaning.json", manifest)
    if output_dir:
        save_json(Path(output_dir) / "cleaning.json", manifest)
    return manifest
