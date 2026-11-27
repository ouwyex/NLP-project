from src.hybrid import combine


def test_model_pair_overlapping_a_rule_pair_is_not_added():
    rules = [("heavy rain", "flood")]
    scored = [("rain", "severe flood", 0.99)]  # boundary variant of the rule pair
    assert combine(rules, scored, 0.5) == rules


def test_new_pair_added_only_above_threshold():
    rules = [("drought", "crop failure")]
    scored = [("smoking", "lung cancer", 0.8), ("stress", "insomnia", 0.4)]
    assert combine(rules, scored, 0.5) == [("drought", "crop failure"), ("smoking", "lung cancer")]
    assert combine(rules, scored, 0.9) == rules


def test_added_pairs_deduplicated_by_confidence():
    scored = [("smoking", "lung cancer", 0.6), ("smoking", "cancer", 0.9)]
    assert combine([], scored, 0.5) == [("smoking", "cancer")]


def test_rule_pairs_are_never_dropped():
    assert combine([("a", "b")], [], 0.5) == [("a", "b")]
