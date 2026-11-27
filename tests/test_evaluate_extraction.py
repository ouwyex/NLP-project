import json

import pytest

from eval.evaluate_extraction import (
    main, match_pairs, normalize_phrase, overlap_match, score_pairs, score_sentences,
    strict_match, token_overlap)


# ---- normalization and token overlap
def test_normalize_lowercases_and_drops_punctuation_and_spacing():
    assert normalize_phrase("  Crop-Failure, ") == ("crop", "failure")
    assert normalize_phrase("") == ()
    assert normalize_phrase(None) == ()
    assert normalize_phrase("...") == ()


def test_token_overlap_formula_uses_longer_phrase():
    assert token_overlap(("a", "b"), ("a", "b")) == 1.0
    assert token_overlap(("a", "b"), ("a", "b", "c", "d")) == 0.5  # 2 shared / 4
    assert token_overlap(("a", "b", "c"), ("a",)) == pytest.approx(1 / 3)
    assert token_overlap(("a", "a"), ("a", "b")) == 0.5  # multiset: only one "a" is shared
    assert token_overlap((), ("a",)) == 0.0
    assert token_overlap((), ()) == 0.0


# ---- strict criterion
def test_strict_full_match_after_normalization():
    assert strict_match(("Heavy rain", "flood"), ("heavy  rain", "Flood."))


def test_strict_rejects_partial_swapped_and_empty():
    assert not strict_match(("heavy rain", "flood"), ("rain", "flood"))
    assert not strict_match(("flood", "heavy rain"), ("heavy rain", "flood"))  # direction matters
    assert not strict_match(("", "flood"), ("", "flood"))  # empty cause never matches
    assert not strict_match(("rain", ""), ("rain", ""))
    assert not strict_match(("", ""), ("", ""))


# ---- overlap criterion
def test_overlap_full_match():
    assert overlap_match(("crop failure", "price rise"), ("crop failure", "price rise"))


def test_overlap_exactly_fifty_percent_matches_on_both_sides():
    # cause: 1 shared / max(2, 2) = 0.5, effect: 2 shared / max(2, 4) = 0.5
    assert overlap_match(("heavy rain", "price rise"), ("heavy storm", "price rise sharply today"))


def test_overlap_just_below_fifty_percent_fails():
    # cause overlap 1/3 < 0.5
    assert not overlap_match(("heavy rain today", "flood"), ("heavy", "flood"))
    # one side below the threshold is enough to reject
    assert not overlap_match(("heavy rain", "flood"), ("heavy rain", "river"))


def test_overlap_empty_phrases_never_match():
    assert not overlap_match(("", "flood"), ("rain", "flood"))
    assert not overlap_match(("rain", ""), ("rain", ""))
    assert not overlap_match(("", ""), ("", ""))


def test_overlap_threshold_is_configurable():
    assert not overlap_match(("a b c", "x"), ("a", "x"), threshold=0.5)
    assert overlap_match(("a b c", "x"), ("a", "x"), threshold=0.3)


# ---- one-to-one matching
def test_match_pairs_counts_tp_fp_fn():
    gold = [("drought", "crop failure"), ("crop failure", "price rise")]
    pred = [("drought", "crop failure"), ("war", "famine")]
    assert match_pairs(pred, gold, "strict") == (1, 1, 1)


def test_duplicate_predictions_are_not_rewarded():
    gold = [("rain", "flood")]
    pred = [("rain", "flood"), ("Rain", "flood.")]
    assert match_pairs(pred, gold, "strict") == (1, 0, 0)


def test_one_prediction_cannot_match_two_gold_pairs():
    gold = [("heavy rain", "flood"), ("heavy storm", "flood")]
    pred = [("heavy rain", "flood")]
    # overlap would accept both gold pairs, but only one gold pair may be consumed
    assert match_pairs(pred, gold, "overlap") == (1, 0, 1)


def test_overlap_prefers_the_better_candidate():
    gold = [("heavy rain", "flood"), ("rain", "flood")]
    pred = [("rain", "flood")]
    assert match_pairs(pred, gold, "overlap") == (1, 0, 1)
    # the exact gold pair is consumed (score 2.0), not the 50% one
    assert match_pairs(pred, [("heavy rain", "flood")], "strict") == (0, 1, 1)


def test_empty_inputs():
    assert match_pairs([], [], "strict") == (0, 0, 0)
    assert match_pairs([("a", "b")], [], "overlap") == (0, 1, 0)
    assert match_pairs([], [("a", "b")], "overlap") == (0, 0, 1)
    assert match_pairs([("", "")], [("", "")], "strict") == (0, 1, 1)


def test_unknown_criterion_raises():
    with pytest.raises(ValueError):
        match_pairs([("a", "b")], [("a", "b")], "fuzzy")


# ---- aggregation by language
RECORDS = [
    {"text": "t1", "relations": [["heavy rain", "flood"]]},                       # lang defaults to en
    {"text": "t2", "relations": [["a b", "c d"]], "lang": "ru"},
    {"text": "t3", "relations": []},
]


def test_score_pairs_by_language_and_criterion():
    preds = [[("heavy rain", "flood")], [("a x", "c d")], [("spurious", "pair")]]
    res = score_pairs(preds, RECORDS)
    en, ru = res["by_lang"]["en"], res["by_lang"]["ru"]
    assert (en["strict"]["tp"], en["strict"]["fp"], en["strict"]["fn"]) == (1, 1, 0)  # t3 is en
    assert (ru["strict"]["tp"], ru["strict"]["fn"]) == (0, 1)
    assert (ru["overlap"]["tp"], ru["overlap"]["fn"]) == (1, 0)  # "a x" vs "a b" = 0.5
    overall = res["overall"]["overlap"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (2, 1, 0)
    assert overall["precision"] == pytest.approx(2 / 3)
    assert overall["recall"] == 1.0


def test_score_pairs_length_mismatch_raises():
    with pytest.raises(ValueError):
        score_pairs([[]], RECORDS)


def test_score_sentences():
    res = score_sentences([True, False, True], RECORDS)
    overall = res["overall"]["sentence"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (1, 1, 1)
    assert res["by_lang"]["ru"]["sentence"]["fn"] == 1


# ---- CLI
def test_cli_scores_predictions_file_and_writes_json(tmp_path):
    data = tmp_path / "gold.json"
    data.write_text(json.dumps(RECORDS), encoding="utf-8")
    preds = tmp_path / "preds.json"
    preds.write_text(json.dumps([[["heavy rain", "flood"]], [["a b", "c d"]], []]), encoding="utf-8")
    out = tmp_path / "results" / "out.json"
    results = main(["--predictions", str(preds), "--data", str(data), "--output", str(out)])
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["sample"]["records_by_lang"] == {"en": 2, "ru": 1}
    assert saved["methods"]["predictions_file"]["pair_level"]["overall"]["strict"]["f1"] == 1.0
    assert results["methods"]["predictions_file"]["sentence_level"]["overall"]["sentence"]["f1"] == 1.0


def test_cli_rules_method_end_to_end(tmp_path):
    data = tmp_path / "gold.json"
    data.write_text(json.dumps([{"text": "Drought leads to crop failure.",
                                 "relations": [["drought", "crop failure"]]}]), encoding="utf-8")
    out = tmp_path / "rules.json"
    results = main(["--method", "rules", "--data", str(data), "--output", str(out)])
    assert results["methods"]["rules"]["pair_level"]["overall"]["strict"]["f1"] == 1.0
    assert out.exists()


def test_cli_builtin_method_rejects_non_english_records(tmp_path):
    data = tmp_path / "gold.json"
    data.write_text(json.dumps([{"text": "x", "relations": [], "lang": "ru"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="English-only"):
        main(["--method", "rules", "--data", str(data), "--output", str(tmp_path / "o.json")])


def test_cli_requires_exactly_one_source(tmp_path):
    with pytest.raises(SystemExit):
        main(["--data", str(tmp_path / "none.json")])
