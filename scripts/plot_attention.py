"""Save attention-map heatmaps of the BiLSTM+attention tagger for a few sentences.

    python scripts/plot_attention.py --model models/tagger_attn_s17.pt \
        --text "Drought leads to crop failure." --out results/attention_drought.png

One figure per sentence: the head-averaged map plus one panel per head. Rows are query tokens,
columns are key tokens; each row sums to 1 over the real (non-padding) tokens.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.tagger import attention_map, load_checkpoint, predict_tags

DEFAULT_TEXTS = (
    "Drought leads to crop failure.",
    "Heavy rain caused severe flooding in the valley.",
)


def plot(model, vocab, text, out):
    tokens, weights = attention_map(model, vocab, text)
    _, tags = predict_tags(model, vocab, text)
    labels = [f"{t}\n{g}" if g != "O" else t for t, g in zip(tokens, tags)]
    maps = [("mean of heads", weights.mean(0))] + [(f"head {i + 1}", w) for i, w in enumerate(weights)]
    cols = 3
    rows = -(-len(maps) // cols)
    n = len(tokens)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * max(3.2, 0.55 * n), rows * max(3.2, 0.55 * n)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, m) in zip(axes.flat, maps):
        ax.axis("on")
        im = ax.imshow(m.numpy(), vmin=0, cmap="viridis")  # per-panel scale: weights are ~1/n
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=7)
    fig.suptitle(f"{text}\n(row = query token, column = attended token; line 2 = predicted tag)", fontsize=9)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/tagger.pt")
    p.add_argument("--text", action="append", help="sentence (repeatable); default: two example sentences")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--prefix", default="attention")
    a = p.parse_args(argv)
    model, vocab = load_checkpoint(a.model)
    for i, text in enumerate(a.text or DEFAULT_TEXTS, 1):
        plot(model, vocab, text, Path(a.out_dir) / f"{a.prefix}_{i}.png")


if __name__ == "__main__":
    main()
