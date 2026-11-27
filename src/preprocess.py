"""English text preprocessing for the causal relation baseline."""

import os
from functools import lru_cache

import spacy


DEFAULT_MODEL = "en_core_web_sm"


@lru_cache(maxsize=4)
def get_nlp(model_name: str | None = None):
    """Load and cache a spaCy pipeline, with an actionable missing-model error."""
    name = model_name or os.getenv("CAUSAL_ENGINE_SPACY_MODEL", DEFAULT_MODEL)
    try:
        return spacy.load(name)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{name}' is not installed. Install it with: "
            f"python -m spacy download {name}"
        ) from exc


def parse(text: str, model_name: str | None = None):
    """Parse non-empty English text with the configured spaCy model."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty")
    return get_nlp(model_name)(text)
