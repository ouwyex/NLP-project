"""Edge attributes: polarity, negated, hedged; lexicons; graph merge rules; serialization."""
import json

import pytest

from src.extract import Relation
from src.extractors import extract_pairs, extract_relations_full
from src.graph import GRAPH_VERSION, CausalGraph
from src.lexicon import LEXICON_DIR, load_lexicon
from src.pipeline import build_graph, run
from src.polarity import analyze
from src.preprocess import parse
from src.reasoning import find_chains


def relation(text, cause, effect):
    """The extracted relation (cause, effect) of ``text``, denied relations included."""
    found = [r for r in extract_relations_full(parse(text), "rules", include_negated=True)
             if (r.cause, r.effect) == (cause, effect)]
    assert len(found) == 1, f"{text!r}: expected one ({cause} -> {effect}), got {found}"
    return found[0]


# (sentence, cause, effect, polarity, negated, hedged)
CASES = [
    # polarity from the effect phrase
    ("Drought leads to crop failure.", "drought", "crop failure", -1, False, False),
    ("Low interest rates lead to higher prices.", "low interest rate", "high price", +1, False, False),
    ("Crop failure causes prices to rise.", "crop failure", "price rise", +1, False, False),
    ("Prices rose because of the crop failure.", "crop failure", "price rise", +1, False, False),
    ("The crop failure was caused by drought.", "drought", "crop failure", -1, False, False),
    ("Tax cuts cause an increase in investment.", "tax cut", "increase in investment", +1, False, False),
    ("Pollution causes a decline in fish stocks.", "pollution", "decline in fish stock", -1, False, False),
    ("Heavy rain causes floods.", "heavy rain", "flood", 0, False, False),
    # polarity from the linking verb or particle
    ("Vaccines reduce infections.", "vaccine", "infection", -1, False, False),
    ("Subsidies boost solar sales.", "subsidy", "solar sale", +1, False, False),
    ("Rising demand drives up prices.", "rise demand", "price", +1, False, False),
    ("Competition drives down prices.", "competition", "price", -1, False, False),
    # cues in the cause phrase are ignored; verb and effect cues multiply
    ("Higher taxes reduce consumer spending.", "high tax", "consumer spending", -1, False, False),
    ("Reduced demand causes lower prices.", "reduced demand", "low price", -1, False, False),
    ("Better irrigation reduces crop failure.", "well irrigation", "crop failure", +1, False, False),
    # negation
    ("Heavy rain does not cause floods.", "heavy rain", "flood", 0, True, False),
    ("Smoking doesn't lead to better health.", "smoking", "well health", 0, True, False),
    ("Smoking cannot cause cancer.", "smoking", "cancer", 0, True, False),
    ("There is no evidence that smoking causes lung cancer.", "smoking", "lung cancer", 0, True, False),
    ("Rain fell. Consequently, prices did not rise.", "rain fall", "price not rise", +1, True, False),
    # hedging
    ("Smoking may cause lung cancer.", "smoking", "lung cancer", 0, False, True),
    ("Stress might lead to higher blood pressure.", "stress", "high blood pressure", +1, False, True),
    ("Drought is likely to cause crop failure.", "drought", "crop failure", -1, False, True),
    ("Rising prices could reduce demand.", "rise price", "demand", -1, False, True),
    ("Smoking tends to increase the risk of cancer.", "smoking", "risk of cancer", +1, False, True),
    # both, and a modal that is not a hedge
    ("Policy changes may not reduce unemployment.", "policy change", "unemployment", -1, True, True),
    ("Experts say that smoking can lead to lung cancer.", "smoking", "lung cancer", 0, False, False),
]


@pytest.mark.parametrize("text,cause,effect,polarity,negated,hedged", CASES,
                         ids=[c[0] for c in CASES])
def test_attributes_of_extracted_relation(text, cause, effect, polarity, negated, hedged):
    rel = relation(text, cause, effect)
    assert (rel.polarity, rel.negated, rel.hedged) == (polarity, negated, hedged)


# ---- scope: cues belong to the relation they are attached to
def test_negation_applies_only_to_its_own_clause():
    text = "Rain does not cause floods, but drought causes famine."
    assert relation(text, "rain", "flood").negated is True
    assert relation(text, "drought", "famine").negated is False


def test_hedge_applies_only_to_its_own_clause():
    text = "Rain may cause floods, but drought causes famine."
    assert relation(text, "rain", "flood").hedged is True
    assert relation(text, "drought", "famine").hedged is False


def test_main_clause_negation_does_not_reach_a_relative_clause():
    rel = relation("Drought, which causes crop failure, did not surprise farmers.",
                   "drought", "crop failure")
    assert (rel.polarity, rel.negated) == (-1, False)


def test_negation_in_the_cause_phrase_is_not_a_denial():
    # "not war" is a contrast inside the cause, not a denial of the relation
    assert extract_relations_full(parse("Drought, not war, causes famine."), "rules")


# ---- direct use of analyze() with hand-picked spans
def spans(text, cause, effect):
    doc = parse(text)
    pick = lambda word: [t for t in doc if t.lower_ == word]  # noqa: E731
    return pick(cause), pick(effect)


def test_analyze_reads_the_linking_verb():
    assert analyze(*spans("Vaccines reduce infections.", "vaccines", "infections")).polarity == -1
    assert analyze(*spans("Vaccines increase infections.", "vaccines", "infections")).polarity == +1
    assert analyze(*spans("Vaccines affect infections.", "vaccines", "infections")).polarity == 0


def test_analyze_particle_after_a_decrease_verb_is_not_flipped_twice():
    attrs = analyze(*spans("Overload will slow down the server.", "overload", "server"))
    assert attrs.polarity == -1


def test_give_rise_to_is_not_an_increase_cue():
    assert relation("The plague gave rise to new religious movements.",
                    "plague", "new religious movement").polarity == 0


def test_analyze_without_effect_tokens_returns_defaults():
    attrs = analyze([], [])
    assert (attrs.polarity, attrs.negated, attrs.hedged) == (0, False, False)


# ---- new influence verbs stay conservative
@pytest.mark.parametrize("text", [
    "The company reduced its staff.",
    "Google increased its revenue.",
    "The law forced the company to reduce emissions.",
    "Prices increased.",
    "She boosted her score.",
])
def test_influence_verbs_need_a_non_agentive_subject_and_a_direct_object(text):
    assert extract_relations_full(parse(text), "rules") == []


# ---- denied relations: extraction views
def test_denied_relations_are_dropped_by_default_and_kept_on_request():
    text = "Heavy rain does not cause floods."
    assert extract_pairs(parse(text), "rules") == set()
    assert extract_relations_full(parse(text), "rules") == []
    kept = extract_relations_full(parse(text), "rules", include_negated=True)
    assert [(r.cause, r.effect, r.negated) for r in kept] == [("heavy rain", "flood", True)]


def test_hedged_relations_are_still_extracted_as_pairs():
    assert ("smoking", "lung cancer") in extract_pairs(parse("Smoking may cause lung cancer."), "rules")


# ---- lexicon file
def test_lexicon_contains_the_core_cue_words_and_no_overlap():
    lex = load_lexicon("en")
    for word in ("rise", "increase", "boost", "raise", "grow", "improve", "higher", "more"):
        assert word in lex.increase
    for word in ("fall", "reduce", "decrease", "drop", "decline", "failure", "shortage", "lower", "less"):
        assert word in lex.decrease
    assert not lex.increase & lex.decrease
    assert {"may", "might", "could", "possibly", "likely"} <= lex.hedge


def test_lexicon_file_is_plain_json_keyed_for_other_languages():
    data = json.loads((LEXICON_DIR / "en.json").read_text(encoding="utf-8"))
    assert data["lang"] == "en"
    assert {"increase", "decrease", "negation", "hedge", "particles"} <= set(data)


def test_missing_lexicon_language_raises():
    with pytest.raises(ValueError, match="no lexicon"):
        load_lexicon("xx")


# ---- graph edges
def edge(graph, cause, effect):
    return graph.g[cause][effect]


def test_relation_defaults_keep_the_old_constructor_valid():
    rel = Relation("a", "b", "a causes b.")
    assert (rel.polarity, rel.negated, rel.hedged) == (0, False, False)


def test_graph_edges_carry_attributes():
    graph = build_graph("Drought leads to crop failure. Crop failure may cause prices to rise.")
    first, second = edge(graph, "drought", "crop failure"), edge(graph, "crop failure", "price rise")
    assert (first["polarity"], first["negated"], first["hedged"]) == (-1, False, False)
    assert (second["polarity"], second["negated"], second["hedged"]) == (+1, False, True)
    assert first["relation"] == "CAUSES" and first["sources"] == ["Drought leads to crop failure."]


def test_negated_edge_is_stored_but_not_followed_by_path_search():
    graph = build_graph("Heavy rain does not cause floods.")
    assert edge(graph, "heavy rain", "flood")["negated"] is True
    assert find_chains(graph, "heavy rain", "flood") == []
    assert len(find_chains(graph, "heavy rain", "flood", include_negated=True)) == 1
    assert "No causal link" in run("Heavy rain does not cause floods.", "Does heavy rain affect floods?")


def test_assertion_wins_over_denial_and_keeps_the_denial():
    graph = CausalGraph()
    graph.add_relation(Relation("a", "b", "a causes b."))
    graph.add_relation(Relation("a", "b", "a does not cause b.", negated=True))
    data = edge(graph, "a", "b")
    assert data["negated"] is False
    assert data["sources"] == ["a causes b."] and data["negated_sources"] == ["a does not cause b."]


def test_assertion_replaces_a_denied_edge_and_keeps_the_denial():
    graph = CausalGraph()
    graph.add_relation(Relation("a", "b", "a does not cause b.", negated=True))
    graph.add_relation(Relation("a", "b", "a causes b.", polarity=1))
    data = edge(graph, "a", "b")
    assert (data["negated"], data["polarity"]) == (False, 1)
    assert data["sources"] == ["a causes b."] and data["negated_sources"] == ["a does not cause b."]


def test_hedged_stays_true_only_while_every_source_is_hedged():
    graph = CausalGraph()
    graph.add_relation(Relation("a", "b", "a may cause b.", hedged=True))
    graph.add_relation(Relation("a", "b", "a might cause b.", hedged=True))
    assert edge(graph, "a", "b")["hedged"] is True
    graph.add_relation(Relation("a", "b", "a causes b."))
    assert edge(graph, "a", "b")["hedged"] is False


def test_polarity_merge_keeps_known_sign_and_zeroes_conflicts():
    graph = CausalGraph()
    graph.add_relation(Relation("a", "b", "s1"))
    graph.add_relation(Relation("a", "b", "s2", polarity=1))
    assert edge(graph, "a", "b")["polarity"] == 1
    graph.add_relation(Relation("a", "b", "s3", polarity=-1))
    assert edge(graph, "a", "b")["polarity"] == 0


# ---- serialization
def sample_graph():
    graph = build_graph("Drought leads to crop failure. Crop failure may cause prices to rise.")
    graph.add_relation(Relation("rain", "flood", "Rain does not cause floods.", negated=True))
    return graph


def test_round_trip_through_dict_and_file(tmp_path):
    graph = sample_graph()
    data = graph.to_dict()
    assert data["format"] == "causal-graph" and data["version"] == GRAPH_VERSION == 2
    assert CausalGraph.from_dict(data).to_dict() == data
    path = tmp_path / "graph.json"
    graph.save(path)
    assert CausalGraph.load(path).to_dict() == data


def test_old_format_without_new_fields_loads_with_defaults():
    old = {"edges": [{"cause": "a", "effect": "b", "relation": "CAUSES", "sources": ["a causes b."]}]}
    graph = CausalGraph.from_dict(old)
    data = edge(graph, "a", "b")
    assert (data["polarity"], data["negated"], data["hedged"], data["negated_sources"]) == (0, False, False, [])
    assert data["sources"] == ["a causes b."]
    assert find_chains(graph, "a", "b")[0]["path"] == ["a", "b"]  # old graphs still answer questions


def test_bare_edge_list_and_unknown_fields_are_accepted():
    graph = CausalGraph.from_dict([{"cause": "a", "effect": "b", "sources": [], "future_field": 1}])
    assert edge(graph, "a", "b")["relation"] == "CAUSES"


def test_newer_format_version_is_rejected():
    with pytest.raises(ValueError, match="newer"):
        CausalGraph.from_dict({"version": GRAPH_VERSION + 1, "edges": []})


def test_version_two_edges_keep_the_version_one_fields():
    edges = sample_graph().to_dict()["edges"]
    assert all({"cause", "effect", "relation", "sources"} <= set(e) for e in edges)
