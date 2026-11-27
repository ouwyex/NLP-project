from eval.bootstrap_ci import _bootstrap, _prf_of, pair_level_examples, sentence_level_examples


def test_prf_of_aggregates_triples():
    m = _prf_of([(2, 1, 0), (1, 0, 1)])
    assert m["precision"] == 3 / 4
    assert m["recall"] == 3 / 4


def test_bootstrap_point_matches_full_sample_metric():
    per_example = [(1, 0, 0)] * 8 + [(0, 1, 1)] * 2
    result = _bootstrap(per_example, n_boot=200, seed=0, confidence=0.95)
    expected = _prf_of(per_example)
    assert result["f1"]["point"] == expected["f1"]
    assert result["precision"]["point"] == expected["precision"]


def test_bootstrap_ci_contains_point_and_is_ordered():
    per_example = [(1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)] * 4
    result = _bootstrap(per_example, n_boot=500, seed=17, confidence=0.95)
    for metric in ("precision", "recall", "f1"):
        m = result[metric]
        assert m["ci_low"] <= m["point"] <= m["ci_high"]


def test_bootstrap_is_deterministic_given_a_seed():
    per_example = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)]
    a = _bootstrap(per_example, n_boot=300, seed=42, confidence=0.95)
    b = _bootstrap(per_example, n_boot=300, seed=42, confidence=0.95)
    assert a == b


def test_bootstrap_narrows_with_more_examples():
    """A larger, consistent sample should give a tighter CI than a small one with the same rate."""
    small = [(1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    large = small * 50
    small_ci = _bootstrap(small, n_boot=1000, seed=0, confidence=0.95)["f1"]
    large_ci = _bootstrap(large, n_boot=1000, seed=0, confidence=0.95)["f1"]
    small_width = small_ci["ci_high"] - small_ci["ci_low"]
    large_width = large_ci["ci_high"] - large_ci["ci_low"]
    assert large_width < small_width


def test_pair_level_examples_counts_tp_fp_fn():
    predictions = [[("drought", "crop failure")], [("rain", "flood")]]
    records = [{"relations": [["drought", "crop failure"]]}, {"relations": [["sun", "heat"]]}]
    triples = pair_level_examples(predictions, records, "strict", 0.5)
    assert triples[0] == (1, 0, 0)
    assert triples[1] == (0, 1, 1)


def test_sentence_level_examples_counts_tp_fp_fn():
    flags = [True, True, False]
    records = [{"relations": [["a", "b"]]}, {"relations": []}, {"relations": [["c", "d"]]}]
    triples = sentence_level_examples(flags, records)
    assert triples == [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
