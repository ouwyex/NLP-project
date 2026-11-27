"""Sentence-level causal classifier: does the sentence state a cause-effect relation?

Embeddings are learned from scratch (no gensim/FastText download); the sentence vector is the
masked mean of word embeddings, followed by an MLP. Split 80/10/10 (see train_tagger.split_of).
gold.json is only used as an external test set, never for training.

    python -m src.classifier --data data/processed/synthetic.jsonl --out models/classifier.pt
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn

from src.spans import tokenize
from src.tagger import PAD, build_vocab, encode
from src.train_tagger import split_of

CONFIG = {"emb_dim": 64, "hidden": 64, "dropout": 0.2}


class CausalClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 64, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.mlp = nn.Sequential(nn.Linear(emb_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != PAD).float().unsqueeze(-1)
        mean = (self.emb(ids) * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.mlp(mean).squeeze(-1)  # logit; > 0 means causal


class BiLSTMClassifier(nn.Module):
    """Embedding -> bidirectional LSTM (packed, so padding is ignored) -> masked mean -> linear."""

    def __init__(self, vocab_size: int, emb_dim: int = 64, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        lengths = (ids != PAD).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(ids), lengths, batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        mask = (ids != PAD).float().unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.fc(self.drop(mean)).squeeze(-1)  # logit; > 0 means causal


def load_bilstm(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = BiLSTMClassifier(len(ckpt["vocab"]), **ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["vocab"]


def _rows(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    splits = {"train": [], "dev": [], "test": []}
    for r in rows:
        tokens = [t for t, _, _ in tokenize(r["text"])]
        if tokens:
            splits[split_of(r["text"])].append((tokens, int(r["cause"] is not None)))
    return splits


def _batch(examples, vocab):
    max_len = max(len(t) for t, _ in examples)
    ids = torch.full((len(examples), max_len), PAD, dtype=torch.long)
    for i, (tokens, _) in enumerate(examples):
        ids[i, :len(tokens)] = torch.tensor(encode(tokens, vocab))
    labels = torch.tensor([y for _, y in examples], dtype=torch.float)
    return ids, labels


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


@torch.no_grad()
def evaluate_examples(model, vocab, examples) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    for start in range(0, len(examples), 128):
        ids, labels = _batch(examples[start:start + 128], vocab)
        pred = (model(ids) > 0).float()
        tp += int(((pred == 1) & (labels == 1)).sum())
        fp += int(((pred == 1) & (labels == 0)).sum())
        fn += int(((pred == 0) & (labels == 1)).sum())
        tn += int(((pred == 0) & (labels == 0)).sum())
    out = prf(tp, fp, fn)
    out["accuracy"] = (tp + tn) / max(1, tp + tn + fp + fn)
    out["n"] = len(examples)
    return out


def load_labeled(path) -> list[tuple[list[str], int]]:
    """Sentence-level labels for an external file (e.g. gold.json): causal iff it has relations."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [([t for t, _, _ in tokenize(ex["text"])], int(bool(ex["relations"]))) for ex in data]


def train(data, out, epochs=5, batch_size=32, lr=1e-3, seed=17, metrics_out=None, gold=None):
    random.seed(seed)
    torch.manual_seed(seed)
    splits = _rows(data)
    vocab = build_vocab([t for t, _ in splits["train"]])
    model = CausalClassifier(len(vocab), **CONFIG)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    best = {"f1": -1.0}
    train_ex = list(splits["train"])
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_ex)
        for start in range(0, len(train_ex), batch_size):
            ids, labels = _batch(train_ex[start:start + batch_size], vocab)
            loss = loss_fn(model(ids), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        dev = evaluate_examples(model, vocab, splits["dev"])
        print(f"epoch {epoch}: dev_f1={dev['f1']:.3f} acc={dev['accuracy']:.3f}")
        if dev["f1"] > best["f1"]:
            best = {"f1": dev["f1"], "epoch": epoch,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "config": CONFIG}, out)
    summary = {"best_epoch": best["epoch"], "synthetic_test": evaluate_examples(model, vocab, splits["test"]),
               "synthetic_dev": evaluate_examples(model, vocab, splits["dev"])}
    if gold:
        summary["gold"] = evaluate_examples(model, vocab, load_labeled(gold))
    if metrics_out:
        Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out}. Best epoch {best['epoch']}.")
    return summary


def load_classifier(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = CausalClassifier(len(ckpt["vocab"]), **ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["vocab"]


def load_binary_jsonl(path) -> list[tuple[list[str], int]]:
    """Rows of {"text", "label"} (e.g. data/processed/semeval_*.jsonl) -> (tokens, label)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            tokens = [t for t, _, _ in tokenize(r["text"])]
            if tokens:
                out.append((tokens, int(r["label"])))
    return out


def train_binary(train_path, test_path, out, epochs=5, batch_size=32, lr=1e-3, seed=17,
                 metrics_out=None, extra_eval=None, model_cls=CausalClassifier,
                 model_config=None):
    """Train on SemEval binary labels with class-balanced loss (pos_weight = neg/pos).

    No dev-based epoch selection: the final epoch is saved, so the test split is only used once.
    extra_eval: optional {name: path_to_gold_json} evaluated at sentence level.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    train_ex = load_binary_jsonl(train_path)
    test_ex = load_binary_jsonl(test_path)
    vocab = build_vocab([t for t, _ in train_ex])
    config = model_config or CONFIG
    model = model_cls(len(vocab), **config)
    n_pos = sum(y for _, y in train_ex)
    n_neg = len(train_ex) - n_pos
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / max(1, n_pos)]))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_ex)
        total = 0.0
        for start in range(0, len(train_ex), batch_size):
            ids, labels = _batch(train_ex[start:start + batch_size], vocab)
            loss = loss_fn(model(ids), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(labels)
        print(f"epoch {epoch}: train_loss={total / len(train_ex):.4f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "config": config}, out)
    summary = {"model": model_cls.__name__, "epochs": epochs, "seed": seed, "pos_weight": n_neg / max(1, n_pos),
               "semeval_test": evaluate_examples(model, vocab, test_ex)}
    for name, path in (extra_eval or {}).items():
        summary[name] = evaluate_examples(model, vocab, load_labeled(path))
    if metrics_out:
        Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out}. SemEval test F1={summary['semeval_test']['f1']:.3f}")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/synthetic.jsonl")
    p.add_argument("--out", default="models/classifier.pt")
    p.add_argument("--metrics", default="models/classifier_metrics.json")
    p.add_argument("--gold", default="data/processed/gold.json")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--semeval", action="store_true",
                   help="train on data/processed/semeval_train.jsonl, test on semeval_test.jsonl")
    p.add_argument("--bilstm", action="store_true", help="with --semeval: train the BiLSTM instead of the MLP")
    a = p.parse_args(argv)
    if a.semeval and a.bilstm:
        train_binary("data/processed/semeval_train.jsonl", "data/processed/semeval_test.jsonl",
                     "models/bilstm_semeval.pt", epochs=a.epochs,
                     metrics_out="models/bilstm_semeval_metrics.json",
                     extra_eval={"gold": a.gold}, model_cls=BiLSTMClassifier,
                     model_config={"emb_dim": 64, "hidden": 64, "dropout": 0.2})
        return
    if a.semeval:
        if a.out == "models/classifier.pt":
            a.out = "models/classifier_semeval.pt"
        if a.metrics == "models/classifier_metrics.json":
            a.metrics = "models/classifier_semeval_metrics.json"
        train_binary("data/processed/semeval_train.jsonl", "data/processed/semeval_test.jsonl",
                     a.out, epochs=a.epochs, metrics_out=a.metrics,
                     extra_eval={"gold": a.gold})
        return
    train(a.data, a.out, epochs=a.epochs, metrics_out=a.metrics, gold=a.gold)


if __name__ == "__main__":
    main()
