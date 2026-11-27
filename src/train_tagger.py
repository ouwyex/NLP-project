"""Train the cause/effect span tagger on synthetic data.

Split: deterministic hash of the sentence text -> 80% train, 10% dev, 10% test.
gold.json is never read here. Model selection uses dev only.

    python -m src.train_tagger --data data/processed/synthetic.jsonl --out models/tagger.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn as nn

from src.spans import ID2TAG, TAG2ID, decode, make_tags, tokenize
from src.tagger import CausalTagger, PAD, build_vocab, encode

CONFIG = {"emb_dim": 100, "hidden": 128, "heads": 4, "dropout": 0.2}


def split_of(text: str) -> str:
    """Deterministic 80/10/10 split by hash of the sentence: 0 -> test, 1 -> dev, rest -> train."""
    bucket = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16) % 10
    return {0: "test", 1: "dev"}.get(bucket, "train")


def load_examples(path: str | Path):
    """Return (train, dev, test, n_skipped). Each example: (tokens, tag_ids, gold_spans)."""
    splits = {"train": [], "dev": [], "test": []}
    skipped = 0
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for row in rows:
        text = row["text"]
        if row["cause"] is None:
            tags = ["O"] * len(tokenize(text))
        else:
            tags = make_tags(text, row["cause"], row["effect"])
            if tags is None:
                skipped += 1
                continue
        tokens = [t for t, _, _ in tokenize(text)]
        ex = (tokens, [TAG2ID[t] for t in tags], decode(tags))
        splits[split_of(text)].append(ex)
    return splits["train"], splits["dev"], splits["test"], skipped


def collate(batch, vocab):
    lengths = torch.tensor([len(t) for t, _, _ in batch])
    max_len = int(lengths.max())
    ids = torch.full((len(batch), max_len), PAD, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (tokens, tag_ids, _) in enumerate(batch):
        ids[i, :len(tokens)] = torch.tensor(encode(tokens, vocab))
        labels[i, :len(tokens)] = torch.tensor(tag_ids)
    return ids, lengths, labels


def span_f1(model, vocab, examples, device="cpu"):
    """Exact-match span F1 over (sentence, label, start, end) tuples."""
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for start in range(0, len(examples), 64):
            chunk = examples[start:start + 64]
            ids, lengths, _ = collate(chunk, vocab)
            pred = model(ids.to(device), lengths.to(device)).argmax(-1).cpu()
            for i, (tokens, _, gold) in enumerate(chunk):
                pred_tags = [ID2TAG[int(p)] for p in pred[i, :len(tokens)]]
                pred_spans = decode(pred_tags)
                g = {(lab, s, e) for lab, spans in gold.items() for s, e in spans}
                p = {(lab, s, e) for lab, spans in pred_spans.items() for s, e in spans}
                tp += len(g & p)
                fp += len(p - g)
                fn += len(g - p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def train(data, out, epochs=15, batch_size=32, lr=1e-3, seed=17, metrics_out=None, attention=True):
    random.seed(seed)
    torch.manual_seed(seed)
    train_ex, dev_ex, _test_ex, skipped = load_examples(data)
    if not train_ex or not dev_ex:
        raise SystemExit("Need non-empty train and dev sets; check the data file.")
    vocab = build_vocab([t for t, _, _ in train_ex])
    config = {**CONFIG, "attention": attention}
    model = CausalTagger(len(vocab), **config)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    best = {"f1": -1.0}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_ex)
        total = 0.0
        for start in range(0, len(train_ex), batch_size):
            ids, lengths, labels = collate(train_ex[start:start + batch_size], vocab)
            logits = model(ids, lengths)
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item()
        dev = span_f1(model, vocab, dev_ex)
        history.append({"epoch": epoch, "loss": total, **{f"dev_{k}": v for k, v in dev.items()}})
        print(f"epoch {epoch}: loss={total:.3f} dev_f1={dev['f1']:.3f} "
              f"(P={dev['precision']:.3f} R={dev['recall']:.3f})")
        if dev["f1"] > best["f1"]:
            best = {"f1": dev["f1"], "epoch": epoch, "state": {k: v.clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "config": config}, out)
    summary = {
        "train_examples": len(train_ex), "dev_examples": len(dev_ex), "skipped_unaligned": skipped,
        "best_epoch": best["epoch"], "best_dev_f1": best["f1"], "epochs": epochs, "seed": seed, "attention": attention,
        "history": history,
    }
    if metrics_out:
        Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best dev F1 {best['f1']:.3f} at epoch {best['epoch']}. Saved {out}.")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/synthetic.jsonl")
    p.add_argument("--out", default="models/tagger.pt")
    p.add_argument("--metrics", default="models/train_metrics.json")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--attention", action=argparse.BooleanOptionalAction, default=True,
                   help="multi-head self-attention layer after the BiLSTM (default on; --no-attention for plain BiLSTM)")
    a = p.parse_args(argv)
    train(a.data, a.out, epochs=a.epochs, seed=a.seed, metrics_out=a.metrics, attention=a.attention)


if __name__ == "__main__":
    main()
