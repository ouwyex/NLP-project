"""Reproducible scoring for the project's small annotated fixture."""
import json
import random

from src.extract import phrase, verb_relations
from src.extractors import DEFAULT_MODEL_PATH, extract_pairs
from src.preprocess import parse


def _score(records, extractor, verbose=False):
    tp = fp = fn = 0
    for ex in records:
        gold = {tuple(pair) for pair in ex["relations"]}
        predicted = extractor(parse(ex["text"]))
        tp += len(gold & predicted)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
        if verbose and gold != predicted:
            print(f"\n{ex['text']}\n  missed: {gold - predicted}\n  extra:  {predicted - gold}")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, tp, fp, fn


def _verb_only(doc):
    """Ablation: keep dependency verb patterns, remove connective patterns."""
    result = set()
    for sent in doc.sents:
        for cause, effect in verb_relations(sent):
            c, e = phrase(cause), phrase(effect)
            if c and e and c != e:
                result.add((c, e))
    return result


def _full(doc, mode="rules", model_path=None):
    return extract_pairs(doc, mode, model_path or DEFAULT_MODEL_PATH)


def evaluate(path="data/processed/gold.json", verbose=True, mode="rules", model_path=None):
    """Score all records and a stable 20% held-out fixture slice (seed 17).

    gold.json is only used here for scoring; no model is trained on it.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    order = list(range(len(data)))
    random.Random(17).shuffle(order)
    n_test = max(1, round(len(order) * .2)) if len(order) > 1 else len(order)
    heldout = [data[i] for i in order[:n_test]]
    scorer = lambda doc: _full(doc, mode, model_path)
    print(f"Extractor: {mode}")
    overall = _score(data, scorer, verbose)
    test = _score(heldout, scorer, verbose)
    ablation = _score(data, _verb_only)
    p, r, f1, tp, fp, fn = overall
    hp, hr, hf, htp, hfp, hfn = test
    print(f"All ({len(data)}): P={p:.2f} R={r:.2f} F1={f1:.2f} (tp={tp}, fp={fp}, fn={fn})")
    print(f"Held-out ({len(heldout)}): P={hp:.2f} R={hr:.2f} F1={hf:.2f} (tp={htp}, fp={hfp}, fn={hfn})")
    ap, ar, af, atp, afp, afn = ablation
    print(f"Ablation, verbs only ({len(data)}): P={ap:.2f} R={ar:.2f} F1={af:.2f} (tp={atp}, fp={afp}, fn={afn})")
    print(f"Remaining examples: {len(data) - len(heldout)}. Seed=17; this fixture is not a benchmark.")
    return p, r, f1


def summary_table(
    data_path="data/processed/synthetic.jsonl",
    gold_path="data/processed/gold.json",
    tagger_path="models/tagger.pt",
    classifier_path="models/classifier.pt",
):
    """Print one comparison table. Every number is computed here from the checkpoints and files."""
    import torch

    from src.classifier import evaluate_examples, load_classifier, load_labeled
    from src.tagger import load_checkpoint
    from src.train_tagger import load_examples, span_f1

    with open(gold_path, encoding="utf-8") as f:
        gold = json.load(f)
    rows = []
    for mode in ("rules", "tagger", "hybrid"):
        scorer = lambda doc, m=mode: _full(doc, m, tagger_path)
        p, r, f1, tp, fp, fn = _score(gold, scorer, verbose=False)
        rows.append((f"relation extraction: {mode}", "gold (30)", p, r, f1, f"tp={tp} fp={fp} fn={fn}"))

    _, _, synth_test, _ = load_examples(data_path)
    tagger, tvocab = load_checkpoint(tagger_path)
    sp = span_f1(tagger, tvocab, synth_test)
    rows.append(("span tagger (BIO)", f"synthetic test ({len(synth_test)})", sp["precision"],
                 sp["recall"], sp["f1"], f"tp={sp['tp']} fp={sp['fp']} fn={sp['fn']}"))

    clf, cvocab = load_classifier(classifier_path)
    from src.classifier import _rows
    splits = _rows(data_path)
    for name, ex in (("causal classifier (MLP)", splits["test"]), ):
        m = evaluate_examples(clf, cvocab, ex)
        rows.append((name, f"synthetic test ({m['n']})", m["precision"], m["recall"], m["f1"],
                     f"acc={m['accuracy']:.3f}"))
    m = evaluate_examples(clf, cvocab, load_labeled(gold_path))
    rows.append(("causal classifier (MLP)", f"gold ({m['n']})", m["precision"], m["recall"], m["f1"],
                 f"acc={m['accuracy']:.3f}"))

    print(f"{'method':<30}{'evaluated on':<24}{'P':>7}{'R':>7}{'F1':>7}  notes")
    for name, data, p, r, f1, note in rows:
        print(f"{name:<30}{data:<24}{p:>7.3f}{r:>7.3f}{f1:>7.3f}  {note}")
    return rows


def _sentence_prf(labels, preds):
    from src.classifier import prf

    tp = sum(1 for y, p in zip(labels, preds) if y and p)
    fp = sum(1 for y, p in zip(labels, preds) if not y and p)
    fn = sum(1 for y, p in zip(labels, preds) if y and not p)
    tn = sum(1 for y, p in zip(labels, preds) if not y and not p)
    m = prf(tp, fp, fn)
    m["accuracy"] = (tp + tn) / max(1, len(labels))
    m["n"] = len(labels)
    return m


def semeval_comparison(
    test_path="data/processed/semeval_test.jsonl",
    gold_path="data/processed/gold.json",
    clf_path="models/classifier_semeval.pt",
):
    """Sentence-level cause-effect detection: MLP classifier vs rule-based extractor.

    Rule-based decision for a sentence = it yields at least one (cause, effect) pair.
    gold label for a sentence = it has at least one annotated relation (gold.json).
    Both methods see exactly the same sentences.
    """
    from src.classifier import (evaluate_examples, load_binary_jsonl, load_bilstm, load_classifier,
                                load_labeled)
    from src.extractors import extract_pairs

    bilstm_path = "models/bilstm_semeval.pt"
    bilstm, bilstm_vocab = load_bilstm(bilstm_path)
    with open(test_path, encoding="utf-8") as f:
        semeval_rows = [json.loads(line) for line in f if line.strip()]
    with open(gold_path, encoding="utf-8") as f:
        gold_rows = json.load(f)
    clf, vocab = load_classifier(clf_path)
    results = {}
    for name, examples, texts_labels in (
        ("semeval_test", load_binary_jsonl(test_path),
         [(r["text"], r["label"]) for r in semeval_rows if r["text"].strip()]),
        ("gold", load_labeled(gold_path),
         [(r["text"], int(bool(r["relations"]))) for r in gold_rows]),
    ):
        labels = [y for _, y in texts_labels]
        clf_m = evaluate_examples(clf, vocab, examples)
        bilstm_m = evaluate_examples(bilstm, bilstm_vocab, examples)
        rule_preds = [bool(extract_pairs(parse(t), "rules")) for t, _ in texts_labels]
        rule_m = _sentence_prf(labels, rule_preds)
        results[name] = {"mlp": clf_m, "bilstm": bilstm_m, "rules": rule_m}
        print(f"\n{name} (n={len(labels)}), sentence-level:")
        print(f"  {'method':<12}{'P':>7}{'R':>7}{'F1':>7}{'acc':>7}")
        for label, m in (("mlp", clf_m), ("bilstm", bilstm_m), ("rules", rule_m)):
            print(f"  {label:<12}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}{m['accuracy']:>7.3f}")
    return results


def gold_test_comparison(path="data/processed/gold_test.json",
                         clf_path="models/classifier_semeval.pt",
                         bilstm_path="models/bilstm_semeval.pt"):
    """Held-out hand-labelled set (90 sentences, not used for any training or rule tuning).

    Sentence level: rules / MLP / BiLSTM on every method.
    Relation level: only rules (MLP and BiLSTM are sentence classifiers and emit no pairs).
    """
    from src.classifier import evaluate_examples, load_bilstm, load_classifier, load_labeled
    from src.extractors import extract_pairs

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    labels = [int(bool(ex["relations"])) for ex in data]
    examples = load_labeled(path)
    clf, clf_vocab = load_classifier(clf_path)
    bilstm, bilstm_vocab = load_bilstm(bilstm_path)
    rule_preds = [bool(extract_pairs(parse(ex["text"]), "rules")) for ex in data]
    sentence = {
        "rules": _sentence_prf(labels, rule_preds),
        "mlp": evaluate_examples(clf, clf_vocab, examples),
        "bilstm": evaluate_examples(bilstm, bilstm_vocab, examples),
    }
    relation = {}
    rp, rr, rf1, rtp, rfp, rfn = _score(data, lambda doc: extract_pairs(doc, "rules"), verbose=False)
    relation["rules"] = {"precision": rp, "recall": rr, "f1": rf1, "tp": rtp, "fp": rfp, "fn": rfn}

    print(f"\ngold_test (n={len(data)}, causal={sum(labels)}, non-causal={len(labels) - sum(labels)})")
    print("sentence level:")
    print(f"  {'method':<12}{'P':>7}{'R':>7}{'F1':>7}{'acc':>7}")
    for name, m in sentence.items():
        print(f"  {name:<12}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}{m['accuracy']:>7.3f}")
    print("relation level (cause, effect pairs, exact match):")
    print(f"  {'method':<12}{'P':>7}{'R':>7}{'F1':>7}  tp fp fn")
    print(f"  {'rules':<12}{rp:>7.3f}{rr:>7.3f}{rf1:>7.3f}  {rtp} {rfp} {rfn}")
    print("  mlp / bilstm: n/a (sentence classifiers, no pairs)")
    return {"sentence": sentence, "relation": relation}


if __name__ == "__main__":
    import argparse

    from src.extractors import MODES

    ap = argparse.ArgumentParser(description="Evaluate relation extraction on gold.json.")
    ap.add_argument("--extractor", choices=MODES, default="rules")
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--table", action="store_true", help="print the summary table for all methods")
    ap.add_argument("--semeval", action="store_true",
                    help="classifier vs rules on semeval_test and gold.json (sentence level)")
    ap.add_argument("--gold-test", action="store_true",
                    help="rules / MLP / BiLSTM on data/processed/gold_test.json")
    args = ap.parse_args()
    if args.gold_test:
        gold_test_comparison()
    elif args.semeval:
        semeval_comparison()
    elif args.table:
        summary_table(tagger_path=args.model)
    else:
        evaluate(verbose=not args.quiet, mode=args.extractor, model_path=args.model)
