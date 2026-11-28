"""End-to-end scenarios: text -> extraction -> graph -> entity resolution -> inference -> answer ->
lexical NLI check. Graph-RAG and model-based NLI are not implemented, so they are not exercised here.

Heavy models are replaced: entity-resolution embeddings come from a fake ``encode_fn``. The one
test that loads the real sentence-transformers model is marked ``slow`` (``pytest -m slow``).
"""
import numpy as np
import pytest

from src.entity_resolution import Embedder, EntityResolver
from src.inference import NONE, POSITIVE, infer
from src.languages import UnsupportedLanguageError
from src.nli import CONTRADICTION, ENTRY, verify, verify_chain
from src.pipeline import build_graph, run, run_inference
from src.reasoning import find_chains

EN_TEXT = "Drought leads to crop failure. Crop failure causes prices to rise."
EN_QUESTION = "How does drought affect prices?"
RU_TEXT = "Засуха привела к неурожаю. Неурожай вызвал рост цен."
RU_QUESTION = "Как засуха влияет на рост цен?"


# 1. English multi-hop: drought raises prices, with evidence, and the claim passes the lexical check
def test_english_text_goes_through_the_whole_pipeline():
    result = run_inference(EN_TEXT, EN_QUESTION)
    assert result.path == ["drought", "crop failure", "price rise"]
    assert result.sign == POSITIVE
    assert result.evidence == [["Drought leads to crop failure."], ["Crop failure causes prices to rise."]]

    answer = run(EN_TEXT, EN_QUESTION)
    assert answer.startswith("drought indirectly causes price rise, through crop failure.")
    assert "1. Drought leads to crop failure." in answer

    chain = find_chains(build_graph(EN_TEXT), "drought", "price rise")[0]
    assert verify_chain(chain).label == ENTRY


# 1b. The wording from the project plan does not produce a chain: "crop yields" and "crop failure"
#     are different nodes, and "raise" is not an extracted verb. The system must say so, not guess.
def test_unlinked_wording_gives_an_honest_no_answer():
    text = "Drought reduces crop yields. Crop failure raises food prices."
    outcome = run_inference(text, "How does drought affect food prices?")
    assert isinstance(outcome, str) and "not found" in outcome


# 2. Russian: the same multi-hop path through the Russian adapter
def test_russian_text_goes_through_the_whole_pipeline():
    result = run_inference(RU_TEXT, RU_QUESTION)
    assert result.path == ["засуха", "неурожай", "рост цена"]
    assert result.sign == POSITIVE
    answer = run(RU_TEXT, RU_QUESTION)
    assert "Засуха привела к неурожаю." in answer and "Неурожай вызвал рост цен." in answer


# 3. Unsupported language: a clear error, not a crash deep in the parser
def test_unsupported_language_gives_a_clear_error():
    with pytest.raises(UnsupportedLanguageError, match="Supported languages"):
        run("Қуаңшылық егіннің шығынына әкелді.", "Қалай?")


# 4. Empty text and a text without causal relations
def test_empty_text_is_rejected_with_a_message():
    with pytest.raises(ValueError, match="empty"):
        run("", EN_QUESTION)


def test_text_without_relations_gives_an_empty_graph_and_a_message():
    text = "The weather was mild. Markets opened on Monday."
    assert build_graph(text).g.number_of_edges() == 0
    assert isinstance(run_inference(text, "How does the weather affect markets?"), str)


# 5. Ambiguous entity: similar but not identical phrases are linked as uncertain, not merged,
#    and the uncertain link is not used as a causal edge
def _fake_encode(texts):
    vectors = {"crop failure": [1.0, 0.0, 0.0], "harvest failure": [0.7, 0.714, 0.0]}
    return np.array([vectors.get(t, [0.0, 0.0, 1.0]) for t in texts], dtype=float)


def test_ambiguous_entities_are_kept_apart_and_marked_uncertain():
    text = "Drought leads to crop failure. Harvest failure causes prices to rise."
    resolver = EntityResolver(Embedder(cache_path=None, encode_fn=_fake_encode))
    graph = build_graph(text, resolver=resolver)
    assert {"crop failure", "harvest failure"} <= set(graph.g.nodes)
    assert graph.uncertain.has_edge("crop failure", "harvest failure")
    assert infer(graph, "drought", "price rise").sign == NONE   # no path through a MAYBE_SAME_AS link


# 6. No path between the entities: an honest "no link" answer
def test_no_path_gives_an_honest_answer():
    text = "Drought leads to crop failure. Rain causes floods."
    assert run(text, "How does drought affect floods?") == "No causal link found in the text."
    assert run_inference(text, "How does drought affect floods?").sign == NONE


def test_denied_relation_is_counter_evidence_not_an_answer():
    result = run_inference("Drought does not cause floods.", "How does drought affect floods?")
    assert result.sign == NONE
    assert [c.edge for c in result.counter_evidence] == [("drought", "flood")]


# 7. A missing tagger checkpoint: hybrid falls back to rules instead of crashing
def test_missing_tagger_checkpoint_falls_back_to_rules_in_hybrid_mode():
    with pytest.warns(UserWarning, match="falls back to rules"):
        answer = run(EN_TEXT, EN_QUESTION, mode="hybrid", model_path="models/does_not_exist.pt")
    assert "drought indirectly causes price rise" in answer


def test_missing_tagger_checkpoint_is_an_error_in_tagger_mode():
    with pytest.raises(FileNotFoundError):
        run(EN_TEXT, EN_QUESTION, mode="tagger", model_path="models/does_not_exist.pt")


# 8. The lexical NLI check rejects a claim that its evidence denies
def test_lexical_check_rejects_a_claim_its_evidence_denies():
    result = verify("Drought directly causes floods.", ["Drought does not cause floods."])
    assert result.label == CONTRADICTION


# Slow integration test: real embedding model (downloads it on first use)
@pytest.mark.slow
def test_full_entity_resolution_with_the_real_embedding_model():
    graph = build_graph(EN_TEXT, resolve="full")
    assert infer(graph, "drought", "price rise").sign == POSITIVE
