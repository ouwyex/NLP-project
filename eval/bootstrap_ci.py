"""Bootstrap confidence intervals for precision/recall/F1.

The point estimates in results/*.json are single numbers from a small sample (gold_test.json
has 90 sentences, en_test.jsonl and ru_test.jsonl are smaller still). This module resamples
records with replacement B times, recomputes the metric each time, and reports a percentile
interval, which answers "is this number noise or a real effect" for the reported sample size.

It is a resampling-based approximation, not an exact test: it treats records as i.i.d. draws,
which both gold_test.json (see CLAUDE.md "Data" on why it is not a fully independent estimate
after the rule extension) and the small language test sets only approximately satisfy. SemEval
test (2717 sentences) gives the tightest intervals here simply because it is much larger.

Usage
-----
    python -m eval.bootstrap_ci --method rules --data data/processed/gold_test.json
    python -m eval.bootstrap_ci --method rules --data data/test/en_test.jsonl --use-adapters
    python -m eval.bootstrap_ci --method rules --data data/test/ru_test.jsonl --use-adapters --no-parser
    python -m eval.bootstrap_ci --semeval mlp_semeval
    python -m eval.bootstrap_ci --semeval bilstm_semeval
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from eval.evaluate_extraction import (
    CRITERIA, DEFAULT_DATA, METHODS, OVERLAP_THRESHOLD, lemmatize_gold, load_records, match_pairs,
    predict_pairs, predict_sentence_labels, prf, sample_info,
)

N_BOOT_DEFAULT = 2000
CONFIDENCE_DEFAULT = 0.95


def _bootstrap(per_example: list[tuple[int, int, int]], n_boot: int, seed: int,
              confidence: float) -> dict:
    """per_example[i] = (tp, fp, fn) contributed by example i. Resamples examples with
    replacement n_boot times and reports a percentile CI for precision/recall/F1."""
    n = len(per_example)
    rng = random.Random(seed)
    point = _prf_of(per_example)
    boot = {"precision": [], "recall": [], "f1": []}
    for _ in range(n_boot):
        sample = [per_example[rng.randrange(n)] for _ in range(n)]
        m = _prf_of(sample)
        for key in boot:
            boot[key].append(m[key])
    alpha = (1 - confidence) / 2
    out = {"n": n, "n_boot": n_boot, "confidence": confidence, "seed": seed}
    for key in boot:
        values = sorted(boot[key])
        lo = values[int(alpha * n_boot)]
        hi = values[min(n_boot - 1, int((1 - alpha) * n_boot))]
        out[key] = {"point": point[key], "ci_low": lo, "ci_high": hi}
    return out


def _prf_of(triples: list[tuple[int, int, int]]) -> dict:
    tp = sum(t[0] for t in triples)
    fp = sum(t[1] for t in triples)
    fn = sum(t[2] for t in triples)
    return prf(tp, fp, fn)


# --------------------------------------------------------------------------- pair / sentence level
def pair_level_examples(predictions, records, criterion: str, threshold: float) -> list[tuple]:
    return [match_pairs(pred, [tuple(p) for p in rec["relations"]], criterion, threshold)
            for pred, rec in zip(predictions, records)]


def sentence_level_examples(flags, records) -> list[tuple]:
    out = []
    for flag, rec in zip(flags, records):
        gold = bool(rec["relations"])
        out.append((int(gold and flag), int(flag and not gold), int(gold and not flag)))
    return out


def bootstrap_method(method: str, records, model_path: str | None = None,
                     threshold: float = OVERLAP_THRESHOLD, use_parser: bool = True,
                     use_adapters: bool = False, n_boot: int = N_BOOT_DEFAULT, seed: int = 0,
                     confidence: float = CONFIDENCE_DEFAULT) -> dict:
    kind, _ = METHODS[method]
    result: dict = {}
    if kind == "pair":
        preds = predict_pairs(method, records, model_path, use_parser, use_adapters)
        result["pair_level"] = {
            crit: _bootstrap(pair_level_examples(preds, records, crit, threshold), n_boot, seed, confidence)
            for crit in CRITERIA
        }
        flags = [bool(p) for p in preds]
    else:
        result["pair_level"] = None
        flags = predict_sentence_labels(method, records, model_path)
    result["sentence_level"] = _bootstrap(sentence_level_examples(flags, records), n_boot, seed, confidence)
    return result


# ---------------------------------------------------------------------------------- SemEval
def bootstrap_semeval(method: str, test_path: str, model_path: str | None = None,
                      n_boot: int = N_BOOT_DEFAULT, seed: int = 0,
                      confidence: float = CONFIDENCE_DEFAULT) -> dict:
    """method is 'mlp_semeval' or 'bilstm_semeval'; sentence-level binary causal/not-causal."""
    import torch

    from src.classifier import _batch, load_binary_jsonl, load_bilstm, load_classifier

    examples = load_binary_jsonl(test_path)
    loader = load_bilstm if method.startswith("bilstm") else load_classifier
    model, vocab = loader(model_path or METHODS[method][1])
    preds = []
    with torch.no_grad():
        for start in range(0, len(examples), 128):
            ids, _ = _batch(examples[start:start + 128], vocab)
            preds.extend((model(ids) > 0).tolist())
    per_example = []
    for (_, label), pred in zip(examples, preds):
        per_example.append((int(label and pred), int(pred and not label), int(label and not pred)))
    return {"n": len(examples), "sentence_level": _bootstrap(per_example, n_boot, seed, confidence)}


# ------------------------------------------------------------------------------------- CLI
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Bootstrap confidence intervals for P/R/F1.")
    ap.add_argument("--method", choices=list(METHODS), help="built-in extraction/classifier method")
    ap.add_argument("--data", default=DEFAULT_DATA, help="gold sample (JSON or JSONL)")
    ap.add_argument("--semeval", choices=["mlp_semeval", "bilstm_semeval"],
                    help="bootstrap a sentence classifier on data/processed/semeval_test.jsonl instead")
    ap.add_argument("--semeval-data", default="data/processed/semeval_test.jsonl")
    ap.add_argument("--model", help="checkpoint override")
    ap.add_argument("--threshold", type=float, default=OVERLAP_THRESHOLD)
    ap.add_argument("--use-adapters", action="store_true")
    ap.add_argument("--no-parser", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--confidence", type=float, default=CONFIDENCE_DEFAULT)
    ap.add_argument("--output", help="results JSON path")
    args = ap.parse_args(argv)
    if bool(args.method) == bool(args.semeval):
        ap.error("give exactly one of --method or --semeval")

    if args.semeval:
        result = bootstrap_semeval(args.semeval, args.semeval_data, args.model, args.n_boot,
                                   args.seed, args.confidence)
        result["sample"] = {"path": args.semeval_data, "n_records": result["n"]}
        name = args.semeval
        default_data = args.semeval_data
    else:
        records = load_records(args.data)
        if args.use_adapters:
            records = lemmatize_gold(records, not args.no_parser)
        result = bootstrap_method(args.method, records, args.model, args.threshold,
                                  not args.no_parser, args.use_adapters, args.n_boot, args.seed,
                                  args.confidence)
        result["sample"] = sample_info(records, args.data)
        name = args.method
        default_data = args.data

    output = Path(args.output) if args.output else Path("results") / f"bootstrap_{name}_{Path(default_data).stem}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    _print(name, result)
    print(f"\nSaved {output}")
    return result


def _print(name: str, result: dict) -> None:
    print(f"{name}: n={result['sample']['n_records']} (95% CI from {result['sentence_level']['n_boot']} "
          f"bootstrap resamples, seed {result['sentence_level']['seed']})")
    if result.get("pair_level"):
        for crit, m in result["pair_level"].items():
            f1 = m["f1"]
            print(f"  pair {crit:<8} F1={f1['point']:.3f}  CI=[{f1['ci_low']:.3f}, {f1['ci_high']:.3f}]")
    m = result["sentence_level"]["f1"]
    print(f"  sentence       F1={m['point']:.3f}  CI=[{m['ci_low']:.3f}, {m['ci_high']:.3f}]")


if __name__ == "__main__":
    main()
