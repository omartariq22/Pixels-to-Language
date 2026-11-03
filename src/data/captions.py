"""Shared, conservative caption cleaning; preserve the original descriptions."""
import re
import unicodedata


def clean_captions(description):
    if not isinstance(description, str):
        return []
    return [re.sub(r"\s+", " ", unicodedata.normalize("NFKC", line)).strip()
            for line in description.splitlines() if line.strip()]
