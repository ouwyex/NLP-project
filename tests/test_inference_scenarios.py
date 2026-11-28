"""Seven small graphs whose inference result is known in advance.

Each graph is built by hand from ``Relation`` objects (no parser), so the expected sign, path,
confidence and warnings are computed from the rules in ``src/inference.py``, not read from output.
"""
import pytest

from src.extract import Relation
from src.graph import CausalGraph
from src.inference import CONFLICT, NEGATIVE, NONE, POSITIVE, InferenceConfig, infer

CONFIG = InferenceConfig(max_length=4, hedge_weight=0.6, decay=0.9)


def graph_of(*edges):
    """edges: (cause, effect, polarity, extra) where extra is a dict of Relation fields."""
    graph = CausalGraph()
    for cause, effect, polarity, extra in edges:
        graph.add_relation(Relation(cause, effect, f"{cause} -> {effect}.", polarity=polarity, **extra))
    return graph


NO_EXTRA = {}
HEDGED = {"hedged": True}
DENIED = {"negated": True}


# 1. Two-step polarity: drought (-) yield (-) price  =>  drought (+) price
def test_two_negative_steps_give_a_positive_total():
    graph = graph_of(("drought", "yield", -1, NO_EXTRA), ("yield", "price", -1, NO_EXTRA))
    result = infer(graph, "drought", "price", CONFIG)
    assert result.sign == POSITIVE
    assert result.path == ["drought", "yield", "price"]
    assert result.evidence == [["drought -> yield."], ["yield -> price."]]
    assert result.warnings == []


# 1b. The middle node's name carries a decrease cue ("crop failure"): it must not be counted twice.
#     drought -[-1]-> crop failure (crop goes down) -[+1]-> price rise  =>  drought raises prices
def test_decrease_cue_in_a_middle_node_name_is_not_counted_twice():
    graph = graph_of(("drought", "crop failure", -1, NO_EXTRA), ("crop failure", "price rise", 1, NO_EXTRA))
    assert infer(graph, "drought", "price rise", CONFIG).sign == POSITIVE


def test_decrease_cue_in_a_russian_middle_node_name_is_not_counted_twice():
    graph = graph_of(("засуха", "неурожай", -1, NO_EXTRA), ("неурожай", "рост цена", 1, NO_EXTRA))
    assert infer(graph, "засуха", "рост цена", CONFIG).sign == POSITIVE


def test_cue_in_the_target_name_does_not_change_a_single_edge():
    graph = graph_of(("drought", "crop failure", -1, NO_EXTRA))
    assert infer(graph, "drought", "crop failure", CONFIG).sign == NEGATIVE


# 2. Three-step chain with three minus signs  =>  minus
def test_three_negative_steps_give_a_negative_total():
    graph = graph_of(("a", "b", -1, NO_EXTRA), ("b", "c", -1, NO_EXTRA), ("c", "d", -1, NO_EXTRA))
    result = infer(graph, "a", "d", CONFIG)
    assert result.sign == NEGATIVE
    assert result.path == ["a", "b", "c", "d"]
    assert len(result.evidence) == 3


# 3. A denied edge is excluded: no path, but the denial is returned as counter-evidence
def test_negated_edge_removes_the_path_and_appears_as_counter_evidence():
    graph = graph_of(("rain", "flood", 1, DENIED), ("flood", "damage", 1, NO_EXTRA))
    result = infer(graph, "rain", "damage", CONFIG)
    assert result.chains == []
    assert result.sign == NONE and result.path == []
    assert len(result.counter_evidence) == 1
    item = result.counter_evidence[0]
    assert item.edge == ("rain", "flood")
    assert item.path == ["rain", "flood", "damage"]
    assert item.sentences == ["rain -> flood."]


# 4. A hedged edge lowers the confidence of the chain
def test_hedged_edge_gives_lower_confidence_than_the_same_edge_unhedged():
    firm = graph_of(("a", "b", 1, NO_EXTRA), ("b", "c", 1, NO_EXTRA))
    hedged = graph_of(("a", "b", 1, HEDGED), ("b", "c", 1, NO_EXTRA))
    firm_conf = infer(firm, "a", "c", CONFIG).confidence
    hedged_conf = infer(hedged, "a", "c", CONFIG).confidence
    assert hedged_conf < firm_conf
    assert hedged_conf == pytest.approx(CONFIG.hedge_weight * firm_conf)
    assert infer(hedged, "a", "c", CONFIG).sign == POSITIVE   # hedging does not change the sign


# 5. Two paths with opposite signs  =>  conflict warning naming both paths
def test_two_paths_with_opposite_signs_give_a_conflict_warning():
    graph = graph_of(
        ("a", "b", 1, NO_EXTRA), ("b", "d", 1, NO_EXTRA),      # a -> b -> d : +
        ("a", "c", -1, NO_EXTRA), ("c", "d", 1, NO_EXTRA),     # a -> c -> d : -
    )
    result = infer(graph, "a", "d", CONFIG)
    assert result.sign == CONFLICT
    conflicts = [w for w in result.warnings if w.startswith("conflicting signs")]
    assert len(conflicts) == 1
    assert "a -> b -> d" in conflicts[0] and "a -> c -> d" in conflicts[0]


# 6. A cycle between source and target  =>  warning, and the search terminates
def test_cycle_between_source_and_target_is_reported_and_search_terminates():
    graph = graph_of(
        ("a", "b", 1, NO_EXTRA), ("b", "c", 1, NO_EXTRA),
        ("c", "b", 1, NO_EXTRA),                                # back edge: b -> c -> b
        ("c", "d", 1, NO_EXTRA),
    )
    result = infer(graph, "a", "d", CONFIG)     # returning at all shows no endless traversal
    assert [c.path for c in result.chains] == [["a", "b", "c", "d"]]
    assert "cycle: b -> c -> b" in result.warnings


# 7. A longer chain has lower confidence than a shorter one
def test_longer_chain_has_lower_confidence_than_a_shorter_one():
    graph = graph_of(
        ("a", "d", 1, NO_EXTRA),                                # direct: 1 edge
        ("a", "b", 1, NO_EXTRA), ("b", "c", 1, NO_EXTRA), ("c", "d", 1, NO_EXTRA),   # 3 edges
    )
    result = infer(graph, "a", "d", CONFIG)
    by_length = {len(c.path): c.confidence for c in result.chains}
    assert by_length[2] > by_length[4]
    assert by_length[2] == pytest.approx(1.0)
    # 3 edges (4 nodes): decay ** (edges - 1) = 0.9 ** 2
    assert by_length[4] == pytest.approx(CONFIG.decay ** 2)
    assert result.path == ["a", "d"]           # the shorter, more confident chain is the answer
