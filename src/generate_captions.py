"""Generate bird captions from image features without reference captions."""
import torch
from PIL import Image, ImageOps

from src.data.transforms import get_test_transforms
from src.training.captioning import load_caption_model


@torch.inference_mode()
def decode(decoder, features, vocabulary, beam_size=1, max_length=30):
    """Return one caption per image. A single beam gives greedy decoding."""
    if not 1 <= beam_size <= len(vocabulary) - 3 or max_length < 1:
        raise ValueError("Use a positive length and a beam size within the usable vocabulary")
    batch = features.size(0)
    device = features.device
    end = vocabulary["<end>"]
    blocked = [vocabulary[token] for token in ("<start>", "<pad>", "<unk>")]
    sequences = torch.full((batch, 1, 1), vocabulary["<start>"], device=device)
    scores = torch.zeros(batch, 1, device=device)
    state = decoder.init_state(features)
    offsets = torch.arange(batch, device=device)[:, None]
    maps = features
    for _ in range(max_length):
        previous = sequences[:, :, -1]
        logits, state, _ = decoder.step(maps, previous.reshape(-1), state)
        log_probs = logits.log_softmax(dim=-1).view(batch, -1, len(vocabulary))
        log_probs[:, :, blocked] = -torch.inf
        # Finished beams keep their cumulative score until the other beams finish.
        finished = previous.eq(end)
        log_probs.masked_fill_(finished.unsqueeze(-1), -torch.inf)
        log_probs[:, :, end].masked_fill_(finished, 0)
        candidates = scores.unsqueeze(-1) + log_probs
        scores, indices = candidates.flatten(1).topk(beam_size, dim=1)
        parents = indices // len(vocabulary)
        words = indices % len(vocabulary)
        # Reorder both LSTM states to follow the surviving parent sentences.
        rows = (offsets * previous.size(1) + parents).flatten()
        state = tuple(t.index_select(0, rows) for t in state)
        sequences = torch.cat((sequences[offsets, parents], words.unsqueeze(-1)), dim=2)
        if words.eq(end).all():
            break
        if previous.size(1) != beam_size:
            maps = features.repeat_interleave(beam_size, dim=0)

    words_by_id = {i: word for word, i in vocabulary.items()}
    return [" ".join(words_by_id[i] for i in ids if i != end)
            for ids in sequences[:, 0, 1:].tolist()]


@torch.inference_mode()
def predict_caption(image_path, checkpoint, method="both", beam_size=5, max_length=30):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with Image.open(image_path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        tensor = get_test_transforms(224)(rgb)
    model, vocabulary = load_caption_model(checkpoint, device)
    features = model.encoder(tensor.unsqueeze(0).to(device))
    result = {"image": str(image_path), "max_length": max_length}
    if method in ("greedy", "both"):
        result["greedy"] = decode(model.decoder, features, vocabulary, 1, max_length)[0]
    if method in ("beam", "both"):
        result["beam_size"] = beam_size
        result["beam"] = decode(model.decoder, features, vocabulary, beam_size, max_length)[0]
    return result
