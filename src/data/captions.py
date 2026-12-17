"""Shared, conservative caption cleaning; preserve the original descriptions."""
import re
import unicodedata


def clean_captions(description):
    if not isinstance(description, str):
        return []
    return [re.sub(r"\s+", " ", unicodedata.normalize("NFKC", line)).strip()
            for line in description.splitlines() if line.strip()]


def tokenize(caption):
    return re.findall(r"\w+(?:'\w+)?", caption.lower())


def build_vocabulary(descriptions):
    """Assign stable IDs using only the supplied training descriptions."""
    words = {word for text in descriptions for caption in clean_captions(text)
             for word in tokenize(caption)}
    tokens = ["<pad>", "<unk>", "<start>", "<end>", *sorted(words)]
    return {token: index for index, token in enumerate(tokens)}


def encode_caption(caption, vocabulary):
    ids = [vocabulary.get(word, vocabulary["<unk>"]) for word in tokenize(caption)]
    return [vocabulary["<start>"], *ids, vocabulary["<end>"]]
