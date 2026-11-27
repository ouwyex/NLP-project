from data.prepare.causal_news import convert_row
from data.prepare.semeval import convert_example


def test_causal_news_builds_char_spans():
    row = convert_row({"id": "n1", "doc_id": "d1", "sentence": "Heavy rain caused floods.",
                       "cause": "Heavy rain", "effect": "floods", "lang": "en"}, 1)
    assert row["cause_span"] == [0, 10]
    assert row["effect_span"] == [18, 24]
    assert row["source"] == "causal_news"


def test_semeval_relation_direction_and_entity_markers():
    sentence = "The <e1>rain</e1> caused <e2>floods</e2>."
    e1_cause = convert_example("1", sentence, "Cause-Effect(e1,e2)")
    e2_cause = convert_example("2", sentence, "Cause-Effect(e2,e1)")
    assert (e1_cause["cause"], e1_cause["effect"]) == ("rain", "floods")
    assert (e2_cause["cause"], e2_cause["effect"]) == ("floods", "rain")
    assert e1_cause["sentence"] == "The rain caused floods."
    assert convert_example("3", sentence, "Other") is None
