"""rules vs XLM-R LoRA model vs precision-first hybrid, on en gold_test, en_test and ru_test.

* The confidence threshold of the hybrid is tuned ONLY on the model's held-out validation split
  (documents listed in ``run_card.json`` -> ``split_doc_ids.validation``, English CNC news). That split
  was also used by the model's training run to pick its checkpoint. No test set is used to choose
  anything (a per-threshold sweep on the test sets is stored as a diagnostic only).
* Model phrases are normalized like the rule phrases (spaCy lemmas via ``src.extract.phrase`` for
  English, ``adapter.normalize`` for Russian) so the comparison with lemmatized gold is fair.
  Validation gold (CNC surface spans) is normalized the same way.

    python -m eval.compare_extraction
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from eval.evaluate_extraction import CRITERIA, lemmatize_gold, load_records, score_pairs
from src.hybrid import combine

ADAPTER = "models/xlmr_cause_effect_lora"
SETS = {"en_gold_test": "data/processed/gold_test.json", "en_test": "data/test/en_test.jsonl",
        "ru_test": "data/test/ru_test.jsonl"}
GRID = [round(0.30 + 0.025 * i, 3) for i in range(29)]  # 0.30 .. 1.00


def _normalizer(lang: str):
    if lang == "en":
        from src.extractors import _normalize
        return _normalize
    from src.languages import get_adapter
    return get_adapter(lang, True).normalize


def validation_records(adapter: str) -> list[dict]:
    ids = set(json.load(open(Path(adapter) / "run_card.json"))["split_doc_ids"]["validation"])
    by_sent = defaultdict(list)
    for fn in ("train.jsonl", "validation.jsonl"):
        for line in open(Path("kaggle_data") / fn, encoding="utf-8"):
            r = json.loads(line)
            if r["doc_id"] in ids:
                by_sent[r["sentence"]].append((r["cause"], r["effect"]))
    norm = _normalizer("en")
    return [{"text": s, "lang": "en", "relations": [[norm(c), norm(e)] for c, e in rel]}
            for s, rel in by_sent.items()]


def rule_predictions(records):
    from eval.evaluate_extraction import predict_pairs
    return predict_pairs("rules", records, use_adapters=True)


def model_predictions(tagger, records):
    out = []
    for rec in records:
        norm = _normalizer(rec.get("lang") or "en")
        best = {}
        for c, e, conf in tagger.extract_scored_pairs(rec["text"]):
            c, e = norm(c), norm(e)
            if c and e and c != e:
                best[(c, e)] = max(best.get((c, e), 0.0), conf)
        out.append([(c, e, v) for (c, e), v in best.items()])
    return out


def _r(m):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}


def score_all(records, rules, scored, threshold):
    return {"rules_v2": score_pairs(rules, records),
            "model": score_pairs([[(c, e) for c, e, v in s if v >= threshold] for s in scored], records),
            "model_no_threshold": score_pairs([[(c, e) for c, e, _ in s] for s in scored], records),
            "hybrid": score_pairs([combine(r, s, threshold) for r, s in zip(rules, scored)], records)}


def table(results) -> str:
    head = f"{'method':<20}{'sample':<14}{'criterion':<10}{'P':>7}{'R':>7}{'F1':>7}   tp fp fn"
    lines = [head, "-" * len(head)]
    for method, per in results["methods"].items():
        for sample, crits in per.items():
            for crit in CRITERIA:
                m = crits[crit]
                lines.append(f"{method:<20}{sample:<14}{crit:<10}{m['precision']:>7.3f}{m['recall']:>7.3f}"
                             f"{m['f1']:>7.3f}   {m['tp']} {m['fp']} {m['fn']}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=ADAPTER)
    ap.add_argument("--output", default="results/extraction_comparison.json")
    args = ap.parse_args()
    from src.model_tagger import ModelTagger
    tagger = ModelTagger(args.adapter)

    # 1. threshold on validation: smallest threshold that keeps hybrid overlap precision >= the
    # project's precision target (0.75); this is a precision-first hybrid (see src/hybrid.py), so
    # the selection criterion must enforce precision, not just maximize F1 (a pure-F1 sweep let the
    # hybrid add enough false positives to drop below the rules' own precision on gold_test).
    # Falls back to max F1 if no threshold on the grid reaches the target.
    PRECISION_TARGET = 0.75
    val = validation_records(args.adapter)
    val_rules = rule_predictions(val)
    val_scored = model_predictions(tagger, val)
    sweep = {t: score_pairs([combine(r, s, t) for r, s in zip(val_rules, val_scored)], val)
             ["overall"]["overlap"] for t in GRID}
    meeting_target = [t for t in GRID if sweep[t]["precision"] >= PRECISION_TARGET]
    target_met = bool(meeting_target)
    best = min(meeting_target) if target_met else max(GRID, key=lambda t: (round(sweep[t]["f1"], 6), t))
    n_gold = sum(len(r["relations"]) for r in val)
    print(f"validation: {len(val)} sentences, {n_gold} gold pairs; chosen threshold {best} "
          f"(hybrid overlap P {sweep[best]['precision']:.3f} R {sweep[best]['recall']:.3f} "
          f"F1 {sweep[best]['f1']:.3f}; precision target {PRECISION_TARGET} "
          f"{'met' if target_met else 'NOT met on validation -- fell back to max F1'})")

    # 2. test sets with the fixed threshold
    results = {"adapter": args.adapter, "threshold": best,
               "threshold_selection": {
                   "sample": "model validation split (CNC news, documents from run_card.json)",
                   "n_sentences": len(val), "n_gold_pairs": n_gold,
                   "criterion": f"smallest threshold with hybrid overlap precision >= "
                                 f"{PRECISION_TARGET} (micro), else max overlap F1",
                   "precision_target": PRECISION_TARGET, "precision_target_met_on_validation": target_met,
                   "sweep": {str(t): _r(m) for t, m in sweep.items()},
                   "note": "this split also picked the checkpoint during training; no ru validation "
                           "data exists, so the same threshold is used for ru"},
               "samples": {}, "methods": {}}
    for name, path in SETS.items():
        records = load_records(path)
        if records[0].get("lang", "en") != "en":
            records = lemmatize_gold(records)
        rules = rule_predictions(records)
        scored = model_predictions(tagger, records)
        for method, summ in score_all(records, rules, scored, best).items():
            results["methods"].setdefault(method, {})[name] = {c: _r(m) for c, m in summ["overall"].items()}
        results["samples"][name] = {
            "path": path, "n_sentences": len(records),
            "n_gold_pairs": sum(len(r["relations"]) for r in records),
            "diagnostic_hybrid_sweep_overlap_not_used_for_selection": {
                str(t): {k: round(m[k], 4) for k in ("precision", "recall", "f1")} for t in GRID[::4]
                for m in [score_pairs([combine(r, s, t) for r, s in zip(rules, scored)],
                                      records)["overall"]["overlap"]]}}
    results["goal"] = {"target": "overlap recall >= 0.35 and precision >= 0.75 on en gold_test"}
    for m, per in results["methods"].items():
        o = per["en_gold_test"]["overlap"]
        results["goal"][m] = {"precision": o["precision"], "recall": o["recall"],
                              "met": o["precision"] >= 0.75 and o["recall"] >= 0.35}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(table(results))
    print(json.dumps(results["goal"], indent=1))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
