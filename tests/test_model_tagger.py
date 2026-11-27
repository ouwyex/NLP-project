from src.model_tagger import _spans


def test_adjacent_same_type_spans_are_merged():
    # "Heavy"/B-CAUSE "rain"/B-CAUSE is the model's observed failure mode for one phrase.
    tags = ["B-CAUSE", "B-CAUSE", "O", "B-EFFECT"]
    assert _spans(tags) == {"CAUSE": [(0, 2)], "EFFECT": [(3, 4)]}


def test_non_adjacent_same_type_spans_stay_separate():
    tags = ["B-CAUSE", "O", "B-CAUSE"]
    assert _spans(tags) == {"CAUSE": [(0, 1), (2, 3)], "EFFECT": []}


def test_different_types_are_not_merged():
    tags = ["B-CAUSE", "B-EFFECT"]
    assert _spans(tags) == {"CAUSE": [(0, 1)], "EFFECT": [(1, 2)]}


def test_normal_bio_span_decodes_as_one_span():
    tags = ["B-CAUSE", "I-CAUSE", "I-CAUSE", "O", "B-EFFECT", "I-EFFECT"]
    assert _spans(tags) == {"CAUSE": [(0, 3)], "EFFECT": [(4, 6)]}


def test_no_tags_returns_empty_spans():
    assert _spans(["O", "O"]) == {"CAUSE": [], "EFFECT": []}
