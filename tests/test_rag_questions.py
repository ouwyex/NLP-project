"""Schema checks for the draft Graph-RAG question set (see docs/rag_questions.md)."""
import json
from pathlib import Path

import pytest

PATH = Path("data/test/rag_questions.jsonl")
FIELDS = {"id", "question", "lang", "doc_id", "source_entity", "target_entity", "gold_chain",
          "gold_polarity", "hops", "hedged", "implicit_links", "verified", "notes"}


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_every_row_has_the_documented_fields_and_a_unique_id(rows):
    assert 30 <= len(rows) <= 40
    assert all(set(r) == FIELDS for r in rows)
    assert len({r["id"] for r in rows}) == len(rows)


def test_answerable_rows_are_consistent(rows):
    for r in [r for r in rows if r["gold_chain"] is not None]:
        assert r["hops"] == len(r["gold_chain"]) - 1 >= 1
        assert r["gold_polarity"] in ("+", "-")
        assert (r["source_entity"], r["target_entity"]) == (r["gold_chain"][0], r["gold_chain"][-1])
        for a, b in r["implicit_links"]:
            assert [a, b] in [list(p) for p in zip(r["gold_chain"], r["gold_chain"][1:])]


def test_unanswerable_rows_have_no_chain_hops_or_polarity(rows):
    unanswerable = [r for r in rows if r["gold_chain"] is None]
    assert 3 <= len(unanswerable) <= 5
    assert all(r["hops"] is None and r["gold_polarity"] is None for r in unanswerable)


def test_languages_and_draft_status(rows):
    ru = sum(r["lang"] == "ru" for r in rows)
    assert {r["lang"] for r in rows} == {"en", "ru"}
    assert ru / len(rows) >= 0.2
    assert not any(r["verified"] for r in rows)   # an LLM-drafted set stays unverified until checked
