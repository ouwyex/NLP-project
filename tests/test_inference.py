import json

import pytest

from src.extract import Relation
from src.graph import CausalGraph
from src.inference import (CONFLICT, NEGATIVE, NONE, POSITIVE, UNKNOWN, InferenceConfig, infer)
from src.pipeline import run_inference


def graph_of(*edges):
    """edges: (cause, effect, polarity[, extra Relation fields])."""
    graph = CausalGraph()
    for cause, effect, polarity, *rest in edges:
        graph.add_relation(Relation(cause, effect, f"{cause} causes {effect}.", polarity=polarity,
                                    **(rest[0] if rest else {})))
    return graph


# ---- sign ---------------------------------------------------------------------------------------
def test_sign_is_the_product_of_edge_polarities():
    result = infer(graph_of(("drought", "yield", -1), ("yield", "price", -1)), "drought", "price")
    assert result.sign == POSITIVE and result.path == ["drought", "yield", "price"]
    result = infer(graph_of(("a", "b", -1), ("b", "c", 1)), "a", "c")
    assert result.sign == NEGATIVE


def test_unknown_polarity_on_any_edge_makes_the_chain_unknown():
    result = infer(graph_of(("a", "b", 1), ("b", "c", 0), ("c", "d", -1)), "a", "d")
    assert result.sign == UNKNOWN and result.chains[0].sign == UNKNOWN


def test_result_carries_path_and_evidence_per_edge():
    result = infer(graph_of(("a", "b", 1), ("b", "c", 1)), "a", "c")
    assert result.evidence == [["a causes b."], ["b causes c."]]
    assert [(s.cause, s.effect) for s in result.chains[0].steps] == [("a", "b"), ("b", "c")]


def test_no_path_gives_none_and_nothing_else():
    result = infer(graph_of(("a", "b", 1)), "b", "a")
    assert (result.sign, result.confidence, result.path, result.chains) == (NONE, 0.0, [], [])


# ---- length limit -------------------------------------------------------------------------------
def long_graph(n):
    nodes = [f"n{i}" for i in range(n + 1)]
    return graph_of(*[(a, b, 1) for a, b in zip(nodes, nodes[1:])]), nodes


def test_default_length_limit_is_four_edges():
    graph, nodes = long_graph(5)
    assert infer(graph, nodes[0], nodes[5]).chains == []
    assert len(infer(graph, nodes[0], nodes[5], InferenceConfig(max_length=5)).chains) == 1
    graph, nodes = long_graph(4)
    assert len(infer(graph, nodes[0], nodes[4]).chains) == 1


# ---- confidence ---------------------------------------------------------------------------------
def test_confidence_is_edge_product_times_length_decay():
    config = InferenceConfig(hedge_weight=0.6, decay=0.9)
    assert infer(graph_of(("a", "b", 1)), "a", "b", config).confidence == pytest.approx(1.0)
    two = infer(graph_of(("a", "b", 1), ("b", "c", 1)), "a", "c", config)
    assert two.confidence == pytest.approx(0.9)
    hedged = infer(graph_of(("a", "b", 1, {"hedged": True}), ("b", "c", 1)), "a", "c", config)
    assert hedged.confidence == pytest.approx(0.6 * 0.9)
    three = infer(graph_of(("a", "b", 1, {"hedged": True}), ("b", "c", 1, {"hedged": True}), ("c", "d", 1)),
                  "a", "d", config)
    assert three.confidence == pytest.approx(0.6 * 0.6 * 0.9 ** 2)


def test_chains_are_ranked_by_confidence():
    # a-b-c-d: 0.9 ** 2 = 0.81; a-x-d with a hedged edge: 0.6 * 0.9 = 0.54
    graph = graph_of(("a", "x", 1, {"hedged": True}), ("x", "d", 1), ("a", "b", 1), ("b", "c", 1), ("c", "d", 1))
    assert [c.path for c in infer(graph, "a", "d").chains] == [["a", "b", "c", "d"], ["a", "x", "d"]]


def test_config_is_validated_and_can_be_loaded(tmp_path):
    for bad in ({"max_length": 0}, {"hedge_weight": 0}, {"decay": 1.5}):
        with pytest.raises(ValueError):
            InferenceConfig(**bad)
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"hedge_weight": 0.5, "max_length": 3}))
    assert InferenceConfig.load(path) == InferenceConfig(max_length=3, hedge_weight=0.5)


# ---- negation: excluded, shown as counter-evidence ----------------------------------------------
def test_denied_edge_is_excluded_and_reported_as_counter_evidence():
    graph = graph_of(("a", "b", 1), ("b", "c", 1, {"negated": True}))
    result = infer(graph, "a", "c")
    assert result.chains == [] and result.sign == NONE
    assert [(c.edge, c.sentences, c.path) for c in result.counter_evidence] == \
        [(("b", "c"), ["b causes c."], ["a", "b", "c"])]


def test_denial_does_not_hide_an_alternative_asserted_path():
    graph = graph_of(("a", "b", 1), ("b", "c", 1, {"negated": True}), ("a", "d", 1), ("d", "c", 1))
    result = infer(graph, "a", "c")
    assert [c.path for c in result.chains] == [["a", "d", "c"]]
    assert result.counter_evidence[0].edge == ("b", "c")


def test_denying_sentences_of_an_asserted_edge_are_counter_evidence():
    graph = graph_of(("a", "b", 1))
    graph.add_relation(Relation("a", "b", "a does not cause b.", negated=True))
    result = infer(graph, "a", "b")
    assert len(result.chains) == 1
    assert result.counter_evidence[0].sentences == ["a does not cause b."]


# ---- conflicts and cycles -----------------------------------------------------------------------
def test_conflicting_signs_warn_with_both_paths():
    graph = graph_of(("a", "b", 1), ("b", "d", 1), ("a", "c", -1), ("c", "d", 1))
    result = infer(graph, "a", "d")
    assert result.sign == CONFLICT and len(result.chains) == 2
    warning, = [w for w in result.warnings if "conflicting" in w]
    assert "a -> b -> d" in warning and "a -> c -> d" in warning


def test_unknown_chain_next_to_known_chain_is_not_a_conflict():
    graph = graph_of(("a", "b", 1), ("b", "d", 1), ("a", "c", 0), ("c", "d", 1))
    result = infer(graph, "a", "d")
    assert result.sign == POSITIVE and result.path == ["a", "b", "d"] and result.warnings == []


def test_cycle_is_reported_and_traversal_terminates():
    graph = graph_of(("a", "b", 1), ("b", "c", 1), ("c", "b", 1), ("c", "d", 1))
    result = infer(graph, "a", "d")
    assert [c.path for c in result.chains] == [["a", "b", "c", "d"]]
    assert result.warnings == ["cycle: b -> c -> b"]


def test_cycle_outside_the_source_target_region_is_not_reported():
    graph = graph_of(("a", "b", 1), ("x", "y", 1), ("y", "x", 1))
    assert infer(graph, "a", "b").warnings == []


# ---- nodes --------------------------------------------------------------------------------------
def test_unknown_nodes_and_identical_nodes_warn():
    graph = graph_of(("a", "b", 1))
    assert "not in the graph" in infer(graph, "a", "zzz").warnings[0]
    assert "same node" in infer(graph, "a", "a").warnings[0]


def test_aliases_are_resolved():
    graph = graph_of(("a", "b", 1))
    graph.add_alias("alpha", "a")
    assert infer(graph, "alpha", "b").path == ["a", "b"]


# ---- output and CLI wiring ----------------------------------------------------------------------
def test_result_is_json_serializable_and_formats_a_report():
    result = infer(graph_of(("a", "b", -1), ("b", "c", -1, {"hedged": True})), "a", "c")
    assert json.loads(json.dumps(result.to_dict()))["sign"] == POSITIVE
    report = result.format()
    assert "sign +" in report and "hedged" in report and "evidence: a causes b." in report


def test_run_inference_from_text_applies_polarity_and_hedging():
    result = run_inference("Drought leads to crop failure. Crop failure may cause prices to rise.",
                           "How does drought affect prices?")
    assert result.sign == POSITIVE   # drought raises prices: "failure" in the middle node is not counted twice
    assert result.confidence == pytest.approx(0.6 * 0.9)
    assert result.evidence[0] == ["Drought leads to crop failure."]


def test_run_inference_reports_denial_as_counter_evidence():
    result = run_inference("Drought leads to crop failure. Crop failure does not cause price rises.",
                           "How does drought affect prices?")
    assert result.chains == [] and result.counter_evidence


def test_run_inference_returns_a_message_when_entities_are_missing():
    assert isinstance(run_inference("Drought leads to crop failure.", "Why?"), str)
