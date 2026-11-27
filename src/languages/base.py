"""The LanguageAdapter interface: everything language-specific that the pipeline needs.

The pipeline (graph, inference, answers) only sees ``Relation`` objects and normalized phrase
strings. An adapter hides how a language gets there: tokenizing, lemmatizing, parsing, which
connectives mark causality, which words increase or decrease, and how a phrase is normalized.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class LanguageAdapter(ABC):
    lang: str = ""

    @abstractmethod
    def tokenize(self, text: str) -> list[str]:
        """Surface tokens of ``text`` (punctuation included)."""

    @abstractmethod
    def lemmatize(self, text: str) -> list[str]:
        """Lower-cased lemma of every non-punctuation token of ``text``."""

    @abstractmethod
    def parse(self, text: str):
        """A spaCy ``Doc`` for non-empty ``text``."""

    @abstractmethod
    def causal_markers(self) -> dict[str, list[tuple[str, ...]]]:
        """Causal connectives by role, as lower-cased surface token tuples (descriptive; e.g.
        ``{"backward": [...], "forward": [...], "verbs": [...]}``)."""

    @abstractmethod
    def polarity_lexicon(self):
        """The ``Lexicon`` (increase / decrease / negation / hedge cues) of the language."""

    @abstractmethod
    def normalize(self, text: str) -> str:
        """Normal form of a phrase: lower-cased lemmas, punctuation and edge function words removed."""

    # Needed to plug an adapter into the pipeline; not part of the six core operations.
    @abstractmethod
    def extract_relations(self, doc, include_negated: bool = False, mode: str = "rules",
                          model_path=None) -> list:
        """``Relation`` objects (cause, effect, sentence, polarity, negated, hedged) in text order."""

    @abstractmethod
    def noun_phrases(self, doc) -> list[str]:
        """Normalized candidate entity phrases of a (question) doc, in text order."""
