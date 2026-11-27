from src.spans import make_tags, decode, TAG2ID


def test_tags_for_simple_sentence():
    text = "Drought leads to crop failure."
    tags = make_tags(text, "Drought", "crop failure")
    assert tags == ["B-C", "O", "O", "B-E", "I-E", "O"]


def test_multiword_cause_and_decode_roundtrip():
    text = "Heavy rain and wind cause floods."
    tags = make_tags(text, "Heavy rain and wind", "floods")
    assert tags is not None
    spans = decode(tags)
    assert spans == {"C": [(0, 4)], "E": [(5, 6)]}


def test_unalignable_returns_none():
    assert make_tags("Rain causes floods.", "drought", "floods") is None


def test_same_phrase_twice_uses_second_occurrence_for_effect():
    text = "Stress causes stress again."
    tags = make_tags(text, "Stress", "stress")
    assert tags[0] == "B-C" and tags[2] == "B-E"


def test_decode_adjacent_spans_of_different_type():
    tags = ["B-C", "I-C", "B-E", "I-E", "O"]
    assert decode(tags) == {"C": [(0, 2)], "E": [(2, 4)]}


def test_tag_ids_are_consistent():
    assert TAG2ID["O"] == 0 and len(TAG2ID) == 5
