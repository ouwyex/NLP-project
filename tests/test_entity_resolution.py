"""Entity resolution: normalization, exact and embedding merges, thresholds, graph integration.

Most tests use a fake embedder (hand-placed unit vectors, so the cosine of every pair is known) and
run offline. One test at the end uses the real sentence-transformers model and is skipped when the
model is not in the local Hugging Face cache.
"""
import json
import math

import numpy as np
import pytest

from scripts.tune_entity_thresholds import prf, tune
from src.entity_resolution import (Embedder, EntityResolver, conflicts, detect_lang, load_thresholds,
                                   normalize)
from src.graph import CausalGraph
from src.pipeline import build_graph
from src.reasoning import find_chains

HIGH, LOW = 0.85, 0.6


def unit(angle_deg):
    a = math.radians(angle_deg)
    return np.array([math.cos(a), math.sin(a)], dtype=np.float32)


def fake_embedder(angles):
    """Embedder whose vectors are 2-D unit vectors at the given angles (cosine = cos of the gap)."""
    def encode(texts):
        return np.stack([unit(angles[t]) for t in texts])
    return Embedder(cache_path=None, encode_fn=encode)


def resolver(angles, high=HIGH, low=LOW):
    return EntityResolver(fake_embedder(angles), high=high, low=low)


# ---- normalization ------------------------------------------------------------------------------
def test_normalize_lowercases_lemmatizes_and_strips_edge_stopwords():
    assert normalize("The Crop Yields") == "crop yield"
    assert normalize("a drought") == "drought"
    assert normalize("  Food   prices. ") == "food price"


def test_normalize_keeps_negation_and_direction_stopwords():
    assert normalize("no price increase") == "no price increase"
    assert normalize("more rain") == "more rain"
    assert normalize("the") == "the"          # only stop words: do not return an empty string


def test_normalize_russian_stub_lowercases_and_strips_stopwords_but_does_not_lemmatize():
    assert detect_lang("Засуха") == "ru" and detect_lang("drought") == "en"
    assert normalize("Засуха") == "засуха"
    assert normalize("и засуха в") == "засуха"
    assert normalize("засухи") == "засухи"     # stub: no lemmatization yet


def test_normalize_rejects_unsupported_language():
    with pytest.raises(ValueError, match="adapter"):
        normalize("жара", lang="kk")


def test_conflicts_detects_direction_and_negation():
    assert conflicts("price increase", "price decrease")
    assert conflicts("no rain", "rain")
    assert not conflicts("price rise", "price increase")
    assert not conflicts("crop yield", "harvest")


# ---- stage 2: exact match -----------------------------------------------------------------------
def test_duplicates_with_the_same_normal_form_merge_without_embeddings():
    res = EntityResolver(None).resolve(["the crop yield", "crop yields", "crop yield", "crop yield", "harvest"])
    assert res.mapping["the crop yield"] == res.mapping["crop yields"] == res.mapping["crop yield"] == "crop yield"
    assert res.mapping["harvest"] == "harvest"
    assert res.uncertain == []


def test_unmerged_phrases_keep_their_original_string():
    assert EntityResolver(None).resolve(["Drought"]).mapping == {"Drought": "Drought"}


# ---- stage 3: embeddings and thresholds ----------------------------------------------------------
def test_pair_above_high_merges():
    res = resolver({"crop yield": 0, "harvest": 20}).resolve(["crop yield", "harvest"])   # cos 0.94
    assert res.mapping["crop yield"] == res.mapping["harvest"]
    assert res.uncertain == []


def test_most_frequent_member_names_the_merged_node():
    res = resolver({"crop yield": 0, "harvest": 20}).resolve(["harvest", "crop yield", "harvest"])
    assert set(res.mapping.values()) == {"harvest"}


def test_antonyms_are_not_merged_even_with_a_near_identical_embedding():
    angles = {"price increase": 0, "price decrease": 5}                                    # cos 0.996
    res = resolver(angles).resolve(["price increase", "price decrease"])
    assert res.mapping["price increase"] != res.mapping["price decrease"]
    assert res.uncertain == []        # a direction conflict is "different", not "uncertain"


def test_negation_is_not_merged():
    res = resolver({"no rain": 0, "rain": 5}).resolve(["no rain", "rain"])
    assert res.mapping["no rain"] != res.mapping["rain"] and res.uncertain == []


def test_pair_between_low_and_high_is_uncertain_and_not_merged():
    res = resolver({"crop yield": 0, "crop price": 45}).resolve(["crop yield", "crop price"])   # cos 0.71
    assert res.mapping["crop yield"] != res.mapping["crop price"]
    assert [(a, b) for a, b, _ in res.uncertain] == [("crop yield", "crop price")]
    assert LOW <= res.uncertain[0][2] < HIGH


def test_pair_below_low_is_different():
    res = resolver({"drought": 0, "stock market": 80}).resolve(["drought", "stock market"])    # cos 0.17
    assert res.mapping["drought"] != res.mapping["stock market"] and res.uncertain == []


def test_chain_of_similar_phrases_does_not_merge_transitively():
    angles = {"a": 0, "b": 25, "c": 50}      # cos(a,b) = cos(b,c) = 0.91, cos(a,c) = 0.64
    res = resolver(angles).resolve(["a", "b", "c"])
    assert len(set(res.mapping.values())) == 2
    assert len(res.uncertain) == 1            # the cluster that stayed apart is kept as uncertain


def test_thresholds_must_be_ordered():
    with pytest.raises(ValueError, match="low"):
        EntityResolver(None, high=0.5, low=0.9)


# ---- embedding cache ----------------------------------------------------------------------------
def test_embeddings_are_cached_in_memory():
    calls = []
    emb = Embedder(cache_path=None, encode_fn=lambda texts: calls.append(list(texts)) or np.ones((len(texts), 3)))
    emb.embed(["x", "y"])
    emb.embed(["y", "x", "z"])
    assert calls == [["x", "y"], ["z"]] and emb.model_calls == 3
    assert np.allclose(np.linalg.norm(emb.embed(["x"]), axis=1), 1.0)     # L2-normalized


def test_embedding_cache_survives_on_disk_and_is_tied_to_the_model(tmp_path):
    path = tmp_path / "cache.npz"
    first = Embedder("model-a", path, encode_fn=lambda t: np.array([[1.0, 2.0]] * len(t)))
    first.embed(["x"])
    second = Embedder("model-a", path, encode_fn=lambda t: pytest.fail("cache miss"))
    assert second.embed(["x"]).shape == (1, 2) and second.model_calls == 0
    other = Embedder("model-b", path, encode_fn=lambda t: np.array([[3.0, 4.0]] * len(t)))
    assert other.embed(["x"])[0].tolist() == pytest.approx([0.6, 0.8])      # model-a vectors not reused


# ---- thresholds file and tuning -----------------------------------------------------------------
def test_load_thresholds_reads_file_and_falls_back(tmp_path):
    assert load_thresholds(tmp_path / "missing.json") == (0.85, 0.65)
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"high": 0.8, "low": 0.5}))
    assert load_thresholds(path) == (0.8, 0.5)


def test_tune_prefers_the_highest_threshold_among_equal_f1_and_keeps_recall_in_low():
    scores = [0.95, 0.90, 0.70, 0.60, 0.40, 0.30]
    labels = [True, True, False, False, False, False]
    high, low, plateau, best = tune(scores, labels, target_recall=1.0)
    assert best == 1.0 and plateau[0] <= 0.71 and high == 0.90 and low == 0.90
    assert prf(scores, labels, high) == (1.0, 1.0, 1.0)
    scores[1] = 0.55                                   # a true pair that falls below the best cut-off
    high, low, _, _ = tune(scores, labels, target_recall=1.0)
    assert low <= 0.55 <= high


def test_checked_in_pairs_file_is_well_formed():
    from scripts.tune_entity_thresholds import PAIRS_PATH, load_pairs
    pairs = load_pairs(PAIRS_PATH)
    assert 30 <= len(pairs) <= 50
    assert all(p["a"] != p["b"] and isinstance(p["same"], bool) for p in pairs)
    assert {True, False} == {p["same"] for p in pairs}
    assert any(p["a"] == "price increase" and p["b"] == "price decrease" and not p["same"] for p in pairs)


# ---- graph integration --------------------------------------------------------------------------
def test_graph_merges_duplicate_entities_and_keeps_all_sources():
    res = resolver({"drought": 0, "dry spell": 15, "crop failure": 90, "harvest failure": 100})
    graph = build_graph("Drought leads to crop failure. Dry spell causes harvest failure.", resolver=res)
    assert len(graph.g.nodes) == 2 and len(graph.g.edges) == 1
    (cause, effect), = graph.g.edges
    assert len(graph.g[cause][effect]["sources"]) == 2
    assert graph.find_node("dry spell") == graph.find_node("drought") == cause     # alias lookup
    assert graph.find_node("harvest failure") == effect
    assert find_chains(graph, graph.find_node("dry spell"), graph.find_node("harvest failure"))


def test_graph_keeps_antonyms_apart():
    res = resolver({"price increase": 0, "price decrease": 3, "unrest": 90, "riot": 120})
    graph = build_graph("Price increase leads to unrest. Price decrease causes riots.", resolver=res)
    assert {"price increase", "price decrease"} <= set(graph.g.nodes)
    assert len(graph.g.edges) == 2 and graph.uncertain_links() == []


def test_graph_keeps_uncertain_pairs_as_separate_link_type():
    res = resolver({"drought": 0, "flooding": 50, "crop failure": 180, "crop damage": 230})  # cos 0.64 / 0.64
    graph = build_graph("Drought leads to crop failure. Flooding causes crop damage.", resolver=res)
    assert len(graph.g.nodes) == 4 and len(graph.g.edges) == 2        # nothing merged
    links = {frozenset((l["a"], l["b"])) for l in graph.uncertain_links()}
    assert links == {frozenset(("drought", "flooding")), frozenset(("crop failure", "crop damage"))}
    assert all(d["relation"] == "MAYBE_SAME_AS" for *_, d in graph.uncertain.edges(data=True))
    # uncertain links are not causal edges, so they never create a path
    assert find_chains(graph, "drought", "crop damage") == []


def test_uncertain_links_and_aliases_survive_serialization(tmp_path):
    res = resolver({"drought": 0, "dry spell": 15, "flooding": 50, "crop failure": 180, "crop damage": 230})
    graph = build_graph("Drought leads to crop failure. Dry spell causes crop failure. "
                        "Flooding causes crop damage.", resolver=res)
    assert graph.aliases and graph.uncertain_links()
    data = graph.to_dict()
    assert data["version"] == 2
    assert CausalGraph.from_dict(data).to_dict() == data
    path = tmp_path / "g.json"
    graph.save(path)
    key = lambda links: sorted(links, key=lambda l: (l["a"], l["b"]))  # noqa: E731
    assert key(CausalGraph.load(path).uncertain_links()) == key(graph.uncertain_links())


def test_graph_without_resolution_fields_loads_with_empty_defaults():
    graph = CausalGraph.from_dict({"version": 2, "edges": [{"cause": "a", "effect": "b", "sources": []}]})
    assert graph.aliases == {} and graph.uncertain_links() == []


def test_resolve_none_leaves_phrases_untouched_and_exact_is_offline():
    text = "Drought leads to crop failure. Crop failure causes prices to rise."
    assert set(build_graph(text, resolve="none").g.edges) == set(build_graph(text, resolve="exact").g.edges)
    with pytest.raises(ValueError, match="resolve"):
        build_graph(text, resolve="bogus")


def test_merge_that_would_create_a_self_loop_is_dropped():
    res = resolver({"crop yield": 0, "harvest": 10})
    graph = build_graph("Crop yield leads to harvest.", resolver=res)
    assert list(graph.g.edges) == []


# ---- real model (skipped when it is not cached locally) -------------------------------------------
@pytest.fixture(scope="module")
def real_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", local_files_only=True)
    except Exception:
        pytest.skip("paraphrase-multilingual-MiniLM-L12-v2 is not available locally")
    return Embedder(cache_path=None)


def test_real_model_merges_cross_lingual_synonyms_and_separates_antonyms(real_embedder):
    res = EntityResolver(real_embedder, high=0.85, low=0.6).resolve(
        ["drought", "засуха", "price increase", "price decrease", "drought", "stock market"])
    assert res.mapping["drought"] == res.mapping["засуха"]
    assert res.mapping["price increase"] != res.mapping["price decrease"]
    assert res.mapping["drought"] != res.mapping["stock market"]
