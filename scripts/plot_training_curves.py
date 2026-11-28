"""Plot train/dev curves from saved *_metrics.json files, and per-class confusion matrices
for the sentence classifiers.

Training curves (results/curves/*.png)
---------------------------------------
- MLP sentence classifier (synthetic): train loss and dev F1 per epoch, from
  models/train_metrics.json.
- BiLSTM span tagger, with attention (seed 1): train loss and dev F1 per epoch, from
  models/tagger_attn_s1_metrics.json. (The with/without attention comparison already lives in
  results/attention/attention_vs_noattention.json; this is just the loss/F1 curve for one run.)
- XLM-R + LoRA (English cause/effect tagger, Causal News Corpus V2, Kaggle): train loss (logged every ~99 steps) and
  eval loss / eval F1 per epoch, from models/xlmr_cause_effect_lora/training_history.json.

Confusion matrices and per-class P/R/F1 (results/confusion/*.json)
--------------------------------------------------------------------
Binary causal / not-causal classification for the MLP (synthetic test split) and the MLP/BiLSTM
SemEval classifiers (semeval_test.jsonl). Per-class metrics treat "not causal" as its own class
(precision_neg = tn / (tn + fn), recall_neg = tn / (tn + fp)), not just the usual positive-class
precision/recall.

Usage: python scripts/plot_training_curves.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CURVES_DIR = Path("results/curves")
CONFUSION_DIR = Path("results/confusion")


# --------------------------------------------------------------------------------- training curves
def _plot_loss_f1(history: list[dict], epoch_key: str, loss_key: str, f1_key: str,
                  title: str, out_path: Path) -> None:
    epochs = [h[epoch_key] for h in history]
    losses = [h[loss_key] for h in history]
    f1s = [h[f1_key] for h in history]

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(epochs, losses, "o-", color="tab:red", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    ax2 = ax1.twinx()
    ax2.plot(epochs, f1s, "o-", color="tab:blue", label="dev F1")
    ax2.set_ylabel("dev F1", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_ylim(0, 1.05)

    plt.title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_classifier_curve() -> Path:
    history = json.loads(Path("models/train_metrics.json").read_text(encoding="utf-8"))["history"]
    out = CURVES_DIR / "classifier_synthetic.png"
    _plot_loss_f1(history, "epoch", "loss", "dev_f1",
                 "MLP sentence classifier (synthetic, seed 17): loss & dev F1", out)
    return out


def plot_tagger_curve(metrics_path: str = "models/tagger_attn_s1_metrics.json") -> Path:
    history = json.loads(Path(metrics_path).read_text(encoding="utf-8"))["history"]
    out = CURVES_DIR / f"{Path(metrics_path).stem}.png"
    _plot_loss_f1(history, "epoch", "loss", "dev_f1",
                 f"BiLSTM span tagger ({Path(metrics_path).stem}): loss & dev F1", out)
    return out


def plot_lora_curve() -> Path:
    log = json.loads(Path("models/xlmr_cause_effect_lora/training_history.json").read_text(encoding="utf-8"))
    train = [(e["epoch"], e["loss"]) for e in log if "loss" in e and "eval_loss" not in e]
    eval_ = [(e["epoch"], e["eval_loss"], e["eval_f1"]) for e in log if "eval_loss" in e]

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot([e for e, _ in train], [l for _, l in train], ".", alpha=0.4, color="tab:red",
             label="train loss (per logging step)")
    ax1.plot([e for e, _, _ in eval_], [l for _, l, _ in eval_], "o-", color="darkred",
             label="eval loss (per epoch)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")

    ax2 = ax1.twinx()
    ax2.plot([e for e, _, _ in eval_], [f for _, _, f in eval_], "o-", color="tab:blue", label="eval F1")
    ax2.set_ylabel("eval F1 (token-level span tagging)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.set_ylim(0, 1.05)

    plt.title("XLM-R + LoRA (en cause/effect tagger, CNC V2, Kaggle T4): loss & eval F1")
    fig.tight_layout()
    out = CURVES_DIR / "lora_xlmr.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------------- confusion matrices
def confusion_matrix(model, vocab, examples) -> dict:
    """examples: list of (tokens, label). Returns tp/fp/fn/tn for the positive ("causal") class."""
    from src.classifier import _batch

    tp = fp = fn = tn = 0
    with torch.no_grad():
        for start in range(0, len(examples), 128):
            batch = examples[start:start + 128]
            ids, labels = _batch(batch, vocab)
            pred = (model(ids) > 0).float()
            tp += int(((pred == 1) & (labels == 1)).sum())
            fp += int(((pred == 1) & (labels == 0)).sum())
            fn += int(((pred == 0) & (labels == 1)).sum())
            tn += int(((pred == 0) & (labels == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def per_class_prf(cm: dict) -> dict:
    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]

    def prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        r = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}

    causal = prf(tp, fp, fn)
    not_causal = prf(tn, fn, fp)   # negative class: swap the roles of tp<->tn, fp<->fn
    n = tp + fp + fn + tn
    accuracy = (tp + tn) / n if n else 0.0
    macro_f1 = (causal["f1"] + not_causal["f1"]) / 2
    return {"confusion_matrix": cm, "accuracy": accuracy, "macro_f1": macro_f1,
            "per_class": {"causal": causal, "not_causal": not_causal}}


def classifier_confusion(name: str, model_path: str, examples, model_cls="mlp") -> dict:
    from src.classifier import BiLSTMClassifier, CausalClassifier, load_bilstm, load_classifier  # noqa: F401

    loader = load_bilstm if model_cls == "bilstm" else load_classifier
    model, vocab = loader(model_path)
    cm = confusion_matrix(model, vocab, examples)
    return {"name": name, "model_path": model_path, "n": len(examples), **per_class_prf(cm)}


def semeval_confusions() -> list[dict]:
    from src.classifier import load_binary_jsonl

    examples = load_binary_jsonl("data/processed/semeval_test.jsonl")
    return [
        classifier_confusion("mlp_semeval", "models/classifier_semeval.pt", examples, "mlp"),
        classifier_confusion("bilstm_semeval", "models/bilstm_semeval.pt", examples, "bilstm"),
    ]


def synthetic_confusion() -> dict:
    from src.classifier import _rows

    test_examples = _rows("data/processed/synthetic.jsonl")["test"]
    return classifier_confusion("mlp_synthetic", "models/classifier.pt", test_examples, "mlp")


def main() -> None:
    curve_paths = [plot_classifier_curve(), plot_tagger_curve(), plot_lora_curve()]
    for path in curve_paths:
        print(f"wrote {path}")

    confusions = semeval_confusions() + [synthetic_confusion()]
    CONFUSION_DIR.mkdir(parents=True, exist_ok=True)
    for result in confusions:
        out = CONFUSION_DIR / f"{result['name']}.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        causal, not_causal = result["per_class"]["causal"], result["per_class"]["not_causal"]
        print(f"{result['name']} (n={result['n']}): accuracy={result['accuracy']:.3f} "
              f"macro_f1={result['macro_f1']:.3f}  "
              f"causal F1={causal['f1']:.3f}  not_causal F1={not_causal['f1']:.3f} -> {out}")


if __name__ == "__main__":
    main()
