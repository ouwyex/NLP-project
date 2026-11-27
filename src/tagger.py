"""BiLSTM + multi-head self-attention tagger for cause/effect spans (PyTorch)."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.spans import TAGS, tokenize

PAD, UNK = 0, 1


def build_vocab(sentences: list[list[str]], min_freq: int = 1) -> dict[str, int]:
    counts = Counter(tok.lower() for sent in sentences for tok in sent)
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for word, c in counts.most_common():
        if c >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    return [vocab.get(t.lower(), UNK) for t in tokens]


class MultiHeadSelfAttention(nn.Module):
    """Scaled dot-product multi-head self-attention, implemented here (no nn.MultiheadAttention)."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor, return_weights: bool = False):
        """x: (b, t, dim); pad_mask: (b, t) bool, True at padding positions.

        Returns the (b, t, dim) output, or ``(output, weights)`` with ``weights`` of shape
        (b, heads, t, t) (before dropout) when ``return_weights`` is set. Padding keys get weight 0.
        """
        b, t, _ = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # (b, h, t, t)
        scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = self.out((self.drop(weights) @ v).transpose(1, 2).reshape(b, t, -1))
        return (out, weights) if return_weights else out


class CausalTagger(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 100, hidden: int = 128,
                 heads: int = 4, dropout: float = 0.2, n_tags: int = len(TAGS),
                 attention: bool = True):
        super().__init__()
        self.use_attention = attention
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        if attention:  # optional layer: BiLSTM -> MHA -> residual + LayerNorm
            self.attn = MultiHeadSelfAttention(2 * hidden, heads, dropout=dropout)
            self.norm = nn.LayerNorm(2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, n_tags)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor, return_attention: bool = False):
        """Tag logits (b, t, n_tags); with ``return_attention`` also the (b, heads, t, t) weights
        (``None`` if the model was built without the attention layer)."""
        max_len = int(lengths.max())
        x = self.drop(self.emb(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=max_len)
        pad_mask = torch.arange(max_len, device=ids.device)[None, :] >= lengths[:, None]
        weights = None
        if self.use_attention:
            a, weights = self.attn(h, pad_mask, return_weights=True)
            h = self.norm(h + self.drop(a))
        logits = self.out(h)
        return (logits, weights) if return_attention else logits


def load_checkpoint(path: str | Path, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = CausalTagger(len(ckpt["vocab"]), **ckpt["config"])  # old checkpoints lack "attention": default True
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["vocab"]


@torch.no_grad()
def predict_tags(model: CausalTagger, vocab: dict[str, int], text: str) -> tuple[list[str], list[str]]:
    """Return (tokens, predicted tags) for one sentence."""
    tokens = [t for t, _, _ in tokenize(text)]
    if not tokens:
        return [], []
    ids = torch.tensor([encode(tokens, vocab)])
    logits = model(ids, torch.tensor([len(tokens)]))
    return tokens, [TAGS[i] for i in logits[0].argmax(-1).tolist()]


@torch.no_grad()
def attention_map(model: CausalTagger, vocab: dict[str, int], text: str):
    """Return (tokens, weights) with weights of shape (heads, n, n) for one sentence."""
    if not model.use_attention:
        raise ValueError("model was built without the attention layer")
    tokens = [t for t, _, _ in tokenize(text)]
    ids = torch.tensor([encode(tokens, vocab)])
    _, weights = model(ids, torch.tensor([len(tokens)]), return_attention=True)
    return tokens, weights[0]
