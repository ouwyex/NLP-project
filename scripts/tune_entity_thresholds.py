"""Tune the entity-resolution thresholds on data/entity_pairs.jsonl.

``high`` is the cut-off that maximizes F1 of the decision "merge these two phrases" (positive class:
``same``); among equal F1 the highest cut-off wins, because a missed merge is cheaper than a false one.
``low`` is the highest cut-off <= ``high`` that still keeps at least ``--target-recall`` of the same-entity
pairs inside "merge or uncertain", so true pairs that miss ``high`` land in the uncertain band instead
of being lost.

Scores come from ``EntityResolver.similarity``, i.e. including the antonym / negation guard (a
conflicting pair scores -1). The pairs are hand-written (drafted with an LLM assistant, not checked by
a second annotator) and are the same ones the thresholds are tuned on, so the F1 printed here is an
in-sample number, not an estimate of generalization.

    python scripts/tune_entity_thresholds.py            # print the report
    python scripts/tune_entity_thresholds.py --write    # also write data/entity_thresholds.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.entity_resolution import (EMBED_MODEL, THRESHOLDS_PATH, Embedder,  # noqa: E402
                                   EntityResolver, normalize)

PAIRS_PATH = Path(__file__).resolve().parent.parent / "data" / "entity_pairs.jsonl"


def load_pairs(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prf(scores, labels, threshold):
    tp = sum(s >= threshold and y for s, y in zip(scores, labels))
    fp = sum(s >= threshold and not y for s, y in zip(scores, labels))
    fn = sum(s < threshold and y for s, y in zip(scores, labels))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def tune(scores, labels, target_recall=0.95):
    grid = [round(0.30 + 0.01 * i, 2) for i in range(70)]            # 0.30 .. 0.99
    f1 = {t: prf(scores, labels, t)[2] for t in grid}
    best = max(f1.values())
    plateau = [t for t in grid if f1[t] == best]
    high = plateau[-1]
    positives = [s for s, y in zip(scores, labels) if y]
    low = max(t for t in grid if t <= high and sum(s >= t for s in positives) / len(positives) >= target_recall)
    return high, low, plateau, best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", default=str(PAIRS_PATH))
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--write", action="store_true", help=f"write {THRESHOLDS_PATH.name}")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")   # Cyrillic pairs on a cp1252 Windows console

    pairs = load_pairs(args.pairs)
    resolver = EntityResolver(Embedder(), high=1.0, low=0.0)
    scores = [resolver.similarity(normalize(p["a"]), normalize(p["b"])) for p in pairs]
    labels = [bool(p["same"]) for p in pairs]
    high, low, plateau, best = tune(scores, labels, args.target_recall)
    precision, recall, f1 = prf(scores, labels, high)

    print(f"{len(pairs)} pairs ({sum(labels)} same, {len(labels) - sum(labels)} different), model {EMBED_MODEL}")
    print(f"high = {high:.2f}  merge F1 = {f1:.3f} (P {precision:.3f}, R {recall:.3f}); "
          f"F1 is maximal for high in [{plateau[0]:.2f}, {plateau[-1]:.2f}]")
    print(f"low  = {low:.2f}  (keeps >= {args.target_recall:.0%} of same-entity pairs in merge or uncertain)")
    print("In-sample numbers: thresholds were tuned on these same pairs.\n")

    zone = lambda s: "merge" if s >= high else "uncertain" if s >= low else "different"  # noqa: E731
    print(f"{'score':>6}  {'zone':<9} {'gold':<9} {'kind':<14} pair")
    for pair, s in sorted(zip(pairs, scores), key=lambda x: -x[1]):
        gold = "same" if pair["same"] else "different"
        flag = "  <-- error" if (zone(s) == "merge") != pair["same"] and zone(s) != "uncertain" else ""
        print(f"{s:>6.3f}  {zone(s):<9} {gold:<9} {pair['kind']:<14} {pair['a']} / {pair['b']}{flag}")

    table = {}
    for pair, s in zip(pairs, scores):
        key = "same" if pair["same"] else "different"
        table.setdefault(key, {"merge": 0, "uncertain": 0, "different": 0})[zone(s)] += 1
    print("\ngold x zone:", json.dumps(table))

    if args.write:
        THRESHOLDS_PATH.write_text(json.dumps({
            "high": high, "low": low, "model": EMBED_MODEL, "n_pairs": len(pairs),
            "merge_f1_in_sample": round(f1, 4), "target_recall": args.target_recall,
            "note": "tuned on data/entity_pairs.jsonl (LLM-drafted labels); in-sample",
        }, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {THRESHOLDS_PATH}")


if __name__ == "__main__":
    main()
