"""English adapter: a thin wrapper around the existing English modules.

The English logic itself stays in ``src/preprocess.py``, ``src/extract.py``, ``src/polarity.py``
and ``src/lexicon.py`` (their public functions are imported all over the code base and tests), so
this adapter delegates and does not change behavior.
"""
from __future__ import annotations

from src.extract import BACKWARD, CAUSE_VERBS, FORWARD, phrase
from src.languages.base import LanguageAdapter
from src.lexicon import load_lexicon
from src.preprocess import get_nlp, parse as _parse


class EnglishAdapter(LanguageAdapter):
    lang = "en"

    def tokenize(self, text):
        return [t.text for t in get_nlp()(text)]

    def lemmatize(self, text):
        return [t.lemma_.lower() for t in get_nlp()(text) if not t.is_punct and not t.is_space]

    def parse(self, text):
        return _parse(text)

    def causal_markers(self):
        return {"backward": list(BACKWARD), "forward": list(FORWARD),
                "verbs": [(v,) for v in sorted(CAUSE_VERBS)]}

    def polarity_lexicon(self):
        return load_lexicon("en")

    def normalize(self, text):
        return phrase(self.parse(text))

    def extract_relations(self, doc, include_negated=False, mode="rules", model_path=None):
        """The existing extraction modes (rules / model / tagger / hybrid) of ``src.extractors``."""
        from src.extractors import DEFAULT_MODEL_PATH, extract_relations_full
        return extract_relations_full(doc, mode, model_path or DEFAULT_MODEL_PATH, include_negated)

    def noun_phrases(self, doc):
        ents = []
        for nc in doc.noun_chunks:
            words = [t.lemma_.lower() for t in nc if not t.is_stop and not t.is_punct]
            if words:
                ents.append(" ".join(words))
        return ents
