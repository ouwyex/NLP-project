"""Unit tests for the extended English extraction rules.

Every pattern has a positive example (the pair must be extracted) and a negative example (nothing
must be extracted). The negatives are the conservative guards: negation, non-causal senses of the
same words, and malformed or ambiguous constructions.
"""
import pytest

from src.evaluate import _full, _score
from src.extract import extract_relations
from src.extractors import extract_pairs, extract_triples
from src.pipeline import run
from src.preprocess import parse


def pairs(text):
    return {(r.cause, r.effect) for r in extract_relations(parse(text))}


# (pattern, sentence, expected (cause, effect))
POSITIVE = [
    ("is caused by", "Lung cancer is caused by smoking.", ("smoking", "lung cancer")),
    ("is triggered by", "Migraines are triggered by stress.", ("stress", "migraine")),
    ("results from", "Soil erosion results from deforestation.", ("deforestation", "soil erosion")),
    ("due to", "Prices rose due to drought.", ("drought", "price rise")),
    ("owing to", "Prices rose owing to drought.", ("drought", "price rise")),
    ("because of", "Prices rose because of the crop failure.", ("crop failure", "price rise")),
    ("as a result of", "Unemployment rose as a result of the factory closures.",
     ("factory closure", "unemployment rise")),
    ("thanks to (fronted)", "Thanks to new subsidies, solar sales doubled.",
     ("new subsidy", "solar sale double")),
    ("contribute to", "Poor sleep contributes to a weakened immune system.",
     ("poor sleep", "weakened immune system")),
    ("trigger", "Stress triggers migraines.", ("stress", "migraine")),
    ("lead to", "Smoking leads to lung cancer.", ("smoking", "lung cancer")),
    ("result in", "The accident resulted in delays.", ("accident", "delay")),
    ("result in (noun-tagged 'results')", "Heavy smoking results in lung cancer.",
     ("heavy smoking", "lung cancer")),
    ("cause", "Heavy rain causes floods.", ("heavy rain", "flood")),
    ("drive up", "Rising demand drives up prices.", ("rise demand", "price")),
    ("drive up (passive)", "Prices are driven up by speculation.", ("speculation", "price")),
    ("give rise to", "The plague gave rise to new religious movements.",
     ("plague", "new religious movement")),
]


@pytest.mark.parametrize("pattern,text,expected", POSITIVE, ids=[p[0] for p in POSITIVE])
def test_positive_example_is_extracted(pattern, text, expected):
    assert expected in pairs(text)


# (pattern, sentence): no relation may be produced
NEGATIVE = [
    ("is caused by: other passive", "The report was written by the committee."),
    ("is caused by: negated", "The fire was not caused by the storm."),
    ("is triggered by: negated", "The alarm was not triggered by the storm."),
    ("results from: plural noun 'results'", "The results from the experiment were published."),
    ("due to: scheduled 'is due to + infinitive'", "The flight is due to arrive at noon."),
    ("owing to: fronted without comma", "Owing to the drought prices rose."),
    ("because of: no cause", "Prices rose because of."),
    ("as a result of: only 'as a result'", "Prices rose as a result."),
    ("thanks to: gratitude, not fronted", "I want to say thanks to everyone."),
    ("thanks to: fronted without comma", "Thanks to the drought prices rose."),
    ("contribute to: person subject (pronoun)", "He contributed to the charity."),
    ("contribute to: person subject (name)", "Maria contributed to the fund."),
    ("contribute to: negated", "Smoking does not contribute to health."),
    ("trigger: negated", "Stress does not trigger migraines."),
    ("lead to: spatial", "The road leads to Rome."),
    ("lead to: negated", "Smoking does not lead to health."),
    ("result in: negated", "Poor planning does not result in delays."),
    ("result in (noun): noun compound 'test results'", "Test results in Table 2."),
    ("result in (noun): no subject noun", "The results in Table 2 are clear."),
    ("result in (noun): possessive only", "Our results in the first experiment."),
    ("result in (noun): bare demonstrative", "This results in delays."),
    ("cause: negated", "Heavy rain does not cause floods."),
    ("drive: vehicle sense", "She drives a car."),
    ("drive up: negated", "Rising demand does not drive up prices."),
    ("give rise to: ordinary 'give'", "The teacher gave the student a book."),
]


@pytest.mark.parametrize("pattern,text", NEGATIVE, ids=[n[0] for n in NEGATIVE])
def test_negative_example_is_not_extracted(pattern, text):
    assert pairs(text) == set()


# ---- connectives between adjacent sentences
def test_as_a_result_links_previous_clause_to_this_one():
    assert ("drought hit region", "crop fail") in pairs("Drought hit the region. As a result, crops failed.")


def test_as_a_result_without_comma_is_skipped():
    assert pairs("Rain fell. As a result prices rose.") == set()


def test_as_a_result_after_a_question_is_skipped():
    assert pairs("Is it raining? As a result, floods spread.") == set()


def test_therefore_links_previous_clause_to_this_one():
    text = "The company cut jobs. Therefore, unemployment increased."
    assert ("company cut job", "unemployment increase") in pairs(text)


def test_therefore_with_first_person_subject_is_skipped():
    assert pairs("We measured the effect. Therefore, we conclude that it works.") == set()


def test_consequently_uses_the_effect_of_the_previous_relation_as_cause():
    found = pairs("Drought leads to crop failure. Consequently, prices rose.")
    assert ("drought", "crop failure") in found
    assert ("crop failure", "price rise") in found  # chain continues from the proximate cause


def test_consequently_with_discourse_predicate_is_skipped():
    text = "Prices rose sharply. Consequently, it is important to note the trend."
    assert pairs(text) == set()


def test_cross_sentence_marker_inside_a_sentence_is_not_a_link():
    # "As a result of" is the in-sentence marker; it must not also link to the previous sentence.
    found = pairs("Rain fell. As a result of the rain, floods spread.")
    assert found == {("rain", "flood spread")}


def test_first_sentence_has_no_previous_sentence():
    assert pairs("Therefore, prices rose.") == set()


def test_cross_sentence_evidence_cites_both_sentences():
    triples = extract_triples(parse("Drought hit the region. As a result, crops failed."), "rules")
    assert len(triples) == 1
    evidence = triples[0][2]
    assert "Drought hit the region." in evidence and "As a result, crops failed." in evidence


def test_cross_sentence_pairs_reach_extractor_modes_and_answers():
    text = "Drought leads to crop failure. Consequently, prices rose."
    assert ("crop failure", "price rise") in extract_pairs(parse(text), "rules")
    out = run(text, "How does drought affect prices?")
    assert "indirectly" in out and "crop failure" in out


# ---- regression guard on the development fixture
def test_gold_fixture_scores_do_not_regress():
    import json

    with open("data/processed/gold.json", encoding="utf-8") as f:
        data = json.load(f)
    _, _, _, tp, fp, fn = _score(data, lambda doc: _full(doc, "rules"))
    assert (tp, fp, fn) == (30, 0, 0)
