"""Frozen image encoder and attention-based LSTM decoder for bird captioning."""
import torch
from torch import nn

from src.models.shared_encoder import load_shared_encoder


class CaptionEncoder(nn.Module):
    """Map normalized RGB batches from the caption loader to [B, 512, 7, 7]."""

    def __init__(self):
        super().__init__()
        self.encoder = load_shared_encoder(freeze=True)
        self.eval()

    def train(self, mode: bool = True):
        # Keep BatchNorm statistics fixed even when the parent caption model trains.
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
            raise ValueError("Expected normalized RGB images shaped [batch, 3, 224, 224]")
        return self.encoder.forward_features(images)


class CaptionEmbedding(nn.Embedding):
    """Map [batch, length] token IDs to trainable vectors, keeping padding zero."""

    def __init__(self, vocabulary: dict[str, int], embedding_dim: int = 256):
        super().__init__(len(vocabulary), embedding_dim, padding_idx=vocabulary["<pad>"])


class BahdanauAttention(nn.Module):
    """Use the LSTM hidden state to weight the encoder's 49 spatial regions."""

    def __init__(self, hidden_dim: int = 512, attention_dim: int = 256):
        super().__init__()
        self.region_projection = nn.Linear(512, attention_dim)
        self.hidden_projection = nn.Linear(hidden_dim, attention_dim, bias=False)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, features: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return context [B, 512] and spatial weights [B, 49] for one word."""
        if features.ndim != 4 or features.shape[1:] != (512, 7, 7):
            raise ValueError("Expected encoder features shaped [batch, 512, 7, 7]")
        if hidden.shape != (features.size(0), self.hidden_projection.in_features):
            raise ValueError("Expected one LSTM hidden state per image shaped [batch, hidden_dim]")

        regions = features.flatten(2).transpose(1, 2)  # [B, 49, 512]
        query = self.hidden_projection(hidden).unsqueeze(1)
        scores = self.score(torch.tanh(self.region_projection(regions) + query))
        weights = torch.softmax(scores.squeeze(-1), dim=1)
        context = torch.bmm(weights.unsqueeze(1), regions).squeeze(1)
        return context, weights


class CaptionDecoder(nn.Module):
    """Predict the next word from the previous word and attended image regions."""

    def __init__(self, vocabulary: dict[str, int], embedding_dim: int = 256,
                 hidden_dim: int = 512, dropout: float = 0.5):
        super().__init__()
        self.embedding = CaptionEmbedding(vocabulary, embedding_dim)
        self.attention = BahdanauAttention(hidden_dim)
        self.initial_state = nn.Linear(512, 2 * hidden_dim)
        self.lstm = nn.LSTMCell(embedding_dim + 512, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, len(vocabulary))

    def init_state(self, features):
        """Initialize hidden and cell states from the mean of the 49 regions."""
        return self.initial_state(features.mean(dim=(2, 3))).chunk(2, dim=1)

    def step(self, features, previous_word, state):
        """Consume one token per image and return logits, new state and attention."""
        context, weights = self.attention(features, state[0])
        inputs = torch.cat((self.embedding(previous_word), context), dim=1)
        hidden, cell = self.lstm(inputs, state)
        logits = self.output(self.dropout(hidden))
        return logits, (hidden, cell), weights

    def forward(self, features, captions):
        """Teacher forcing with full captions. Score captions[:, 1:] and ignore padding in loss."""
        if captions.ndim != 2 or captions.size(0) != features.size(0) or captions.size(1) < 2:
            raise ValueError("Expected one caption per image with at least start and end tokens")
        state = self.init_state(features)
        scores, attention = [], []
        for word in captions[:, :-1].unbind(dim=1):
            logits, state, weights = self.step(features, word, state)
            scores.append(logits)
            attention.append(weights)
        return torch.stack(scores, dim=1), torch.stack(attention, dim=1)


class CaptionModel(nn.Module):
    """Pair the frozen CUB encoder with a trainable caption decoder."""

    def __init__(self, vocabulary, **decoder_options):
        super().__init__()
        self.encoder = CaptionEncoder()
        self.decoder = CaptionDecoder(vocabulary, **decoder_options)

    def forward(self, images, captions):
        return self.decoder(self.encoder(images), captions)
