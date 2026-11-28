import json

from scripts.make_report import build, main


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _prf(p, r, f, tp, fp, fn):
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def test_every_section_says_not_measured_when_results_are_missing(tmp_path):
    text = build(tmp_path)
    for section in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."):
        assert section in text
    assert text.count("not measured") >= 6
    assert "Graph-RAG is not implemented" in text


def test_extraction_table_copies_numbers_and_states_sample_and_criterion(tmp_path):
    _write(tmp_path / "extraction_comparison.json", {
        "samples": {"en_test": {"n_sentences": 87, "n_gold_pairs": 52}},
        "methods": {"rules_v2": {"en_test": {"strict": _prf(0.0, 0.0, 0.0, 0, 5, 52),
                                             "overlap": _prf(0.2, 0.0192, 0.0351, 1, 4, 51)}}},
        "goal": {"target": "overlap recall >= 0.35", "rules_v2": {"met": False}},
    })
    text = build(tmp_path)
    assert "| rules | en_test.jsonl (en) — held out | 87 | 52 | overlap | 0.200 | 0.019 | 0.035 | 1 | 4 | 51 |" in text
    assert "cause AND effect" in text and "micro-averaged" in text
    assert "Met by: none" in text
    assert "a tendency, not a conclusion" in text


def test_bootstrap_and_classifier_rows(tmp_path):
    ci = {"point": 0.74, "ci_low": 0.70, "ci_high": 0.78}
    _write(tmp_path / "bootstrap_rules_gold_test.json", {
        "sample": {"path": "data/processed/gold_test.json", "n_records": 90},
        "pair_level": {"strict": {"f1": ci}}, "sentence_level": {"f1": ci}})
    _write(tmp_path / "bootstrap_mlp_semeval_semeval_test.json", {"sentence_level": {"f1": ci}})
    _write(tmp_path / "confusion" / "mlp_semeval.json", {
        "name": "mlp_semeval", "n": 2717, "accuracy": 0.939, "macro_f1": 0.853,
        "confusion_matrix": {"tp": 235, "fp": 72, "fn": 93, "tn": 2317},
        "per_class": {"causal": {"f1": 0.740}, "not_causal": {"f1": 0.966}}})
    text = build(tmp_path)
    assert "| gold_test.json | 90 | pair / strict | 0.740 | [0.700, 0.780] |" in text
    assert "| mlp_semeval | SemEval test | 2717 | 235 | 72 | 93 | 2317 | 0.939 | 0.740 | 0.966 | 0.853 | [0.700, 0.780] |" in text


def test_main_writes_the_summary_file(tmp_path):
    out = tmp_path / "SUMMARY.md"
    main(["--results", str(tmp_path), "--output", str(out)])
    assert out.read_text(encoding="utf-8").startswith("# Results summary")
