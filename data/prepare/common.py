"""Shared span and JSONL helpers for prepared causal relation data."""
import json
from pathlib import Path


SCHEMA = ("id", "doc_id", "sentence", "cause", "effect", "cause_span",
          "effect_span", "lang", "source")


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({key: row[key] for key in SCHEMA}, ensure_ascii=False) + "\n")


def span_from_text(sentence, phrase, start_hint=None):
    """Find a phrase as a char span, preferring an optional source offset."""
    if not isinstance(phrase, str) or not phrase:
        return None
    if isinstance(start_hint, int) and sentence[start_hint:start_hint + len(phrase)] == phrase:
        return [start_hint, start_hint + len(phrase)]
    start = sentence.find(phrase)
    if start < 0:
        start = sentence.lower().find(phrase.lower())
    return [start, start + len(phrase)] if start >= 0 else None
