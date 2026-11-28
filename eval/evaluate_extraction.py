"""Standalone evaluation of cause-effect extraction with two pair-matching criteria.

Input
-----
* gold: a JSON list of records ``{"text": str, "relations": [[cause, effect], ...], "lang": "en"}``
  (``lang`` is optional and defaults to ``"en"``), or a ``.jsonl`` file with one sentence per row
  (``text``, ``lang``, ``cause``, ``effect``; ``cause`` null = no relation, as in
  ``data/test/ru_test.jsonl``). In a JSONL row the relation is kept even if the row is marked
  ``negated``: the built-in extractors drop denied relations, so such rows count as misses.
* predictions: one list of ``(cause, effect)`` pairs per gold record, in the same order. Either
  produced by a built-in method (``--method``) or read from a JSON file (``--predictions``) holding
  a list of lists of ``[cause, effect]`` pairs.

Normalization
-------------
A phrase is lower-cased and reduced to its word tokens (regex ``\\w+``), so case, punctuation and
spacing differences are ignored. Lemmatization is NOT applied to English: the built-in extractors already
emit lemmatized phrases, and the English gold files use the same lemma form. Non-English gold
phrases are written in surface form, so for them ``lemmatize_gold`` normalizes the gold phrases with
the language adapter (``adapter.normalize``: lemmas, no punctuation / prepositions / conjunctions),
the same function the extractor uses for its predictions. Pairs are ordered (cause, effect);
a swapped pair does not match.

Matching criteria (a pair = a predicted/gold (cause, effect) of the SAME record)
--------------------------------------------------------------------------------
strict
    The normalized token sequences of the cause AND of the effect are identical. Empty phrases
    never match.

overlap
    For two normalized phrases A and B::

        overlap(A, B) = |multiset(A) & multiset(B)| / max(|A|, |B|)

    i.e. the number of shared tokens (counted with multiplicity) divided by the length of the
    LONGER phrase. A pair matches when overlap(cause) >= 0.5 AND overlap(effect) >= 0.5 (exactly
    50% counts as a match). If either phrase is empty the overlap is 0.

Counting
--------
Matching is one-to-one inside a record: each gold pair can be matched by at most one prediction and
vice versa, so duplicate predictions are not rewarded. Predictions and gold pairs are de-duplicated
after normalization. Candidate matches are assigned greedily, best score first (ties broken by
position); this is exact for strict matching and a close approximation for overlap matching.
tp = matched pairs, fp = unmatched predictions, fn = unmatched gold pairs. Precision, recall and F1
are micro-averaged over all records of a language (and over all records for ``overall``).

Sentence level
--------------
Every method is also scored per sentence: gold label = the record has at least one relation,
prediction = the method outputs at least one pair (pair extractors) or its classifier says
"causal" (sentence classifiers). The classifiers (MLP / BiLSTM) emit no pairs, so their pair-level
metrics are reported as null, never as zero.

Usage
-----
    python -m eval.evaluate_extraction --method rules --data data/processed/gold_test.json
    python -m eval.evaluate_extraction --method all          # results/all_gold_test.json
    (results/baseline.json is a frozen pre-extension snapshot; do not overwrite it.)
    python -m eval.evaluate_extraction --predictions preds.json --data my_gold.json --output results/x.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

OVERLAP_THRESHOLD = 0.5
DEFAULT_LANG = "en"
DEFAULT_DATA = "data/processed/gold_test.json"
CRITERIA = ("strict", "overlap")

# name -> (kind, checkpoint). "pair" methods emit (cause, effect) pairs; "sentence" methods emit
# only a causal / not-causal label per sentence.
METHODS = {
    "rules": ("pair", None),
    "tagger": ("pair", "models/tagger.pt"),
    "hybrid": ("pair", "models/tagger.pt"),
    "mlp_semeval": ("sentence", "models/classifier_semeval.pt"),
    "bilstm_semeval": ("sentence", "models/bilstm_semeval.pt"),
    "mlp_synthetic": ("sentence", "models/classifier.pt"),
}

_WORD_RE = re.compile(r"\w+")


# --------------------------------------------------------------------------- matching primitives
def normalize_phrase(text) -> tuple[str, ...]:
    """Lower-case word tokens of a phrase; None or non-word text gives an empty tuple."""
    if not text:
        return ()
    return tuple(_WORD_RE.findall(str(text).lower()))


def token_overlap(a, b) -> float:
    """Shared tokens (multiset) divided by the length of the longer phrase; 0.0 if either is empty."""
    a, b = tuple(a), tuple(b)
    if not a or not b:
        return 0.0
    shared = sum((Counter(a) & Counter(b)).values())
    return shared / max(len(a), len(b))


def strict_match(pred, gold) -> bool:
    """Both cause and effect have identical normalized tokens (empty phrases never match)."""
    (pc, pe), (gc, ge) = _norm_pair(pred), _norm_pair(gold)
    return bool(pc and pe and gc and ge) and pc == gc and pe == ge


def overlap_match(pred, gold, threshold: float = OVERLAP_THRESHOLD) -> bool:
    """overlap(cause) >= threshold and overlap(effect) >= threshold (see module docstring)."""
    return _overlap_score(pred, gold, threshold) is not None


def _norm_pair(pair) -> tuple[tuple[str, ...], tuple[str, ...]]:
    cause, effect = pair
    return normalize_phrase(cause), normalize_phrase(effect)


def _overlap_score(pred, gold, threshold: float) -> float | None:
    """Sum of both overlaps if both reach the threshold, else None."""
    (pc, pe), (gc, ge) = _norm_pair(pred), _norm_pair(gold)
    oc, oe = token_overlap(pc, gc), token_overlap(pe, ge)
    # 1e-9 guards float rounding for thresholds that are not exactly representable.
    if oc > 0 and oe > 0 and oc >= threshold - 1e-9 and oe >= threshold - 1e-9:
        return oc + oe
    return None


def _score_pair(criterion: str, pred, gold, threshold: float) -> float | None:
    if criterion == "strict":
        return 2.0 if strict_match(pred, gold) else None
    if criterion == "overlap":
        return _overlap_score(pred, gold, threshold)
    raise ValueError(f"criterion must be one of {CRITERIA}")


def _dedupe(pairs) -> list[tuple]:
    """Drop duplicates after normalization, keep order. Pairs with an empty phrase are kept
    (they can never match, so they count as fp or fn)."""
    seen, out = set(), []
    for pair in pairs:
        key = _norm_pair(pair)
        if key in seen:
            continue
        seen.add(key)
        out.append(pair)
    return out


def match_pairs(predicted, gold, criterion: str = "strict",
                threshold: float = OVERLAP_THRESHOLD) -> tuple[int, int, int]:
    """One-to-one matching inside one record. Returns (tp, fp, fn)."""
    predicted, gold = _dedupe(predicted), _dedupe(gold)
    candidates = []
    for i, p in enumerate(predicted):
        for j, g in enumerate(gold):
            score = _score_pair(criterion, p, g, threshold)
            if score is not None:
                candidates.append((-score, i, j))
    candidates.sort()
    used_p, used_g, tp = set(), set(), 0
    for _, i, j in candidates:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tp += 1
    return tp, len(predicted) - tp, len(gold) - tp


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


# ------------------------------------------------------------------------------------ scoring
def _lang(record) -> str:
    return record.get("lang") or DEFAULT_LANG


def score_pairs(predictions, gold_records, threshold: float = OVERLAP_THRESHOLD) -> dict:
    """Pair-level P/R/F1 for both criteria, per language and overall.

    predictions[i] is the list of (cause, effect) pairs for gold_records[i].
    """
    if len(predictions) != len(gold_records):
        raise ValueError(f"{len(predictions)} predictions for {len(gold_records)} gold records")
    counts: dict[str, dict[str, list[int]]] = {}
    for pred, rec in zip(predictions, gold_records):
        per_lang = counts.setdefault(_lang(rec), {c: [0, 0, 0] for c in CRITERIA})
        for criterion in CRITERIA:
            tp, fp, fn = match_pairs(pred, [tuple(p) for p in rec["relations"]], criterion, threshold)
            per_lang[criterion][0] += tp
            per_lang[criterion][1] += fp
            per_lang[criterion][2] += fn
    return _summarize(counts)


def score_sentences(flags, gold_records) -> dict:
    """Sentence-level P/R/F1: flags[i] says whether the method calls record i causal."""
    if len(flags) != len(gold_records):
        raise ValueError(f"{len(flags)} predictions for {len(gold_records)} gold records")
    counts: dict[str, dict[str, list[int]]] = {}
    for flag, rec in zip(flags, gold_records):
        row = counts.setdefault(_lang(rec), {"sentence": [0, 0, 0]})["sentence"]
        gold = bool(rec["relations"])
        row[0] += int(gold and flag)
        row[1] += int(flag and not gold)
        row[2] += int(gold and not flag)
    return _summarize(counts)


def _summarize(counts) -> dict:
    by_lang = {lang: {k: prf(*v) for k, v in crit.items()} for lang, crit in sorted(counts.items())}
    keys = {k for crit in counts.values() for k in crit}
    overall = {k: prf(*[sum(crit[k][i] for crit in counts.values() if k in crit) for i in range(3)])
               for k in sorted(keys)}
    return {"overall": overall, "by_lang": by_lang}


# ------------------------------------------------------------------------- method predictions
def _check_english(records, method: str) -> None:
    for i, rec in enumerate(records):
        if _lang(rec) != DEFAULT_LANG:
            raise ValueError(f"built-in method '{method}' is English-only, but record {i} has "
                             f"lang={_lang(rec)!r}; pass --predictions for other languages")


def _adapter_for(lang: str, use_parser: bool = True):
    from src.languages import get_adapter
    return get_adapter(lang, use_parser)


def predict_pairs(method: str, records, model_path: str | None = None,
                  use_parser: bool = True, use_adapters: bool = False) -> list[list[tuple[str, str]]]:
    """Predicted (cause, effect) pairs per record. English records use the extractor ``method``;
    other languages need ``use_adapters=True`` and the rule-based extractor (``use_parser=False``
    selects the Russian marker-only fallback). Without ``use_adapters`` non-English records raise."""
    from src.extractors import extract_pairs
    from src.preprocess import parse

    if not use_adapters:
        _check_english(records, method)
    path = model_path or METHODS[method][1] or "models/tagger.pt"
    out = []
    for i, rec in enumerate(records):
        lang = _lang(rec)
        if lang == DEFAULT_LANG:
            out.append(sorted(extract_pairs(parse(rec["text"]), method, path)))
            continue
        if method != "rules":
            raise ValueError(f"method '{method}' is English-only, but record {i} has lang={lang!r}; "
                             "use --method rules with --use-adapters, or pass --predictions")
        adapter = _adapter_for(lang, use_parser)
        out.append(sorted({(r.cause, r.effect) for r in adapter.extract_relations(adapter.parse(rec["text"]))}))
    return out


def lemmatize_gold(records, use_parser: bool = True) -> list[dict]:
    """Copy of the records with the gold phrases of non-English records normalized by the adapter."""
    out = []
    for rec in records:
        lang = _lang(rec)
        if lang == DEFAULT_LANG or not rec["relations"]:
            out.append(rec)
            continue
        adapter = _adapter_for(lang, use_parser)
        out.append({**rec, "relations": [[adapter.normalize(c), adapter.normalize(e)]
                                         for c, e in rec["relations"]]})
    return out


def predict_sentence_labels(method: str, records, model_path: str | None = None) -> list[bool]:
    import torch

    from src.classifier import _batch, load_bilstm, load_classifier
    from src.spans import tokenize

    _check_english(records, method)
    loader = load_bilstm if method.startswith("bilstm") else load_classifier
    model, vocab = loader(model_path or METHODS[method][1])
    flags = []
    with torch.no_grad():
        for rec in records:
            tokens = [t for t, _, _ in tokenize(rec["text"])]
            if not tokens:
                flags.append(False)
                continue
            ids, _ = _batch([(tokens, 0)], vocab)
            flags.append(bool(model(ids)[0] > 0))
    return flags


def evaluate_method(method: str, records, model_path: str | None = None,
                    threshold: float = OVERLAP_THRESHOLD, use_parser: bool = True,
                    use_adapters: bool = False) -> dict:
    """Run one built-in method on the records and score it."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {tuple(METHODS)}")
    kind, checkpoint = METHODS[method]
    checkpoint = model_path or checkpoint
    if kind == "pair":
        preds = predict_pairs(method, records, model_path, use_parser, use_adapters)
        flags = [bool(p) for p in preds]
        pair_level = score_pairs(preds, records, threshold)
    else:
        flags = predict_sentence_labels(method, records, model_path)
        pair_level = None  # sentence classifiers emit no pairs: not applicable, not zero
    return {"kind": kind, "checkpoint": checkpoint, "pair_level": pair_level,
            "sentence_level": score_sentences(flags, records)}


def evaluate_predictions(predictions, records, threshold: float = OVERLAP_THRESHOLD) -> dict:
    """Score externally produced pair predictions (one list per record)."""
    flags = [bool(p) for p in predictions]
    return {"kind": "pair", "checkpoint": None, "pair_level": score_pairs(predictions, records, threshold),
            "sentence_level": score_sentences(flags, records)}


# ---------------------------------------------------------------------------------- reporting
def sample_info(records, path) -> dict:
    langs = Counter(_lang(r) for r in records)
    return {"path": str(path), "n_records": len(records),
            "n_causal_records": sum(1 for r in records if r["relations"]),
            "n_gold_pairs": sum(len(r["relations"]) for r in records),
            "n_negated_gold_records": sum(1 for r in records if r.get("negated") and r["relations"]),
            "records_by_lang": dict(sorted(langs.items()))}


def criteria_info(threshold: float) -> dict:
    return {
        "strict": "cause and effect token sequences identical after lower-casing and word tokenization",
        "overlap": f"overlap = shared tokens (multiset) / length of the longer phrase; "
                   f"cause and effect must each reach >= {threshold}",
        "counting": "one-to-one matching per record, micro-averaged; sentence level = at least one "
                    "relation (gold) vs at least one predicted pair / classifier says causal",
    }


def format_table(results: dict) -> str:
    lines = [f"sample: {results['sample']['path']}  n={results['sample']['n_records']} sentences, "
             f"{results['sample']['n_causal_records']} causal, "
             f"{results['sample']['n_gold_pairs']} gold pairs; "
             f"languages: {results['sample']['records_by_lang']}"]
    head = f"{'method':<16}{'lang':<9}{'level / criterion':<20}{'P':>7}{'R':>7}{'F1':>7}  tp fp fn"
    lines += [head, "-" * len(head)]

    def row(name, lang, label, m):
        return (f"{name:<16}{lang:<9}{label:<20}{m['precision']:>7.3f}{m['recall']:>7.3f}"
                f"{m['f1']:>7.3f}  {m['tp']} {m['fp']} {m['fn']}")

    for name, res in results["methods"].items():
        for scope in ["overall", *res["sentence_level"]["by_lang"]]:
            src = (lambda lvl: lvl["overall"] if scope == "overall" else lvl["by_lang"][scope])
            if res["pair_level"] is None:
                lines.append(f"{name:<16}{scope:<9}{'pair':<20}"
                             f"{'n/a (sentence classifier, emits no pairs)'}")
            else:
                for crit in CRITERIA:
                    lines.append(row(name, scope, f"pair: {crit}", src(res["pair_level"])[crit]))
            lines.append(row(name, scope, "sentence", src(res["sentence_level"])["sentence"]))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- CLI
def load_records(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        if str(path).endswith(".jsonl"):
            rows = [json.loads(line) for line in f if line.strip()]
            records = [{"text": r["text"], "lang": r.get("lang") or DEFAULT_LANG, "negated": bool(r.get("negated")),
                        "relations": [[r["cause"], r["effect"]]] if r.get("cause") and r.get("effect") else []}
                       for r in rows]
        else:
            records = json.load(f)
    for i, rec in enumerate(records):
        if "text" not in rec or "relations" not in rec:
            raise ValueError(f"record {i} of {path} needs 'text' and 'relations'")
    return records


def default_output(method: str, data_path) -> Path:
    return Path("results") / f"{method}_{Path(data_path).stem}.json"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Evaluate cause-effect extraction (strict and overlap criteria).")
    ap.add_argument("--method", choices=[*METHODS, "all"],
                    help="built-in method to run, or 'all' for every built-in method")
    ap.add_argument("--predictions", help="JSON list (one entry per record) of [cause, effect] pairs to score")
    ap.add_argument("--data", default=DEFAULT_DATA, help="gold sample (JSON list of records)")
    ap.add_argument("--output", help="results JSON path (default results/<method>_<sample>.json)")
    ap.add_argument("--model", help="checkpoint override (single method only)")
    ap.add_argument("--threshold", type=float, default=OVERLAP_THRESHOLD, help="overlap threshold")
    ap.add_argument("--use-adapters", action="store_true",
                    help="run the language adapters (src/languages) on non-English records; gold phrases "
                         "of those records are lemmatized with the same adapter")
    ap.add_argument("--no-parser", action="store_true",
                    help="Russian records: marker-only extraction without syntactic parsing")
    args = ap.parse_args(argv)
    if bool(args.method) == bool(args.predictions):
        ap.error("give exactly one of --method or --predictions")
    if args.model and args.method in (None, "all"):
        ap.error("--model needs a single --method")

    records = load_records(args.data)
    results = {"sample": sample_info(records, args.data), "criteria": criteria_info(args.threshold),
               "overlap_threshold": args.threshold, "use_parser": not args.no_parser, "methods": {}}
    if args.use_adapters and args.method and any(_lang(r) != DEFAULT_LANG for r in records):
        results["gold_normalization"] = ("non-English gold phrases normalized with the language adapter "
                                         "(lemmas, punctuation / prepositions / conjunctions removed)")
        records = lemmatize_gold(records, not args.no_parser)
    if args.predictions:
        with open(args.predictions, encoding="utf-8") as f:
            predictions = [[tuple(p) for p in pairs] for pairs in json.load(f)]
        results["methods"]["predictions_file"] = evaluate_predictions(predictions, records, args.threshold)
        name = "predictions"
    else:
        names = list(METHODS) if args.method == "all" else [args.method]
        for method in names:
            results["methods"][method] = evaluate_method(method, records, args.model, args.threshold,
                                                          not args.no_parser, args.use_adapters)
        name = args.method
    output = Path(args.output) if args.output else default_output(name, args.data)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(format_table(results))
    print(f"\nSaved {output}")
    return results


if __name__ == "__main__":
    main()
