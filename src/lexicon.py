"""Language lexicons for edge attributes (polarity, negation, hedging).

The word lists live in ``src/lexicons/<lang>.json`` so that another language (e.g. Russian) only
needs a new JSON file with the same keys. Entries match a token's lower-cased surface form or its
lemma (comparatives such as "higher" are lemmatized to "high", so the surface form must be listed).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

LEXICON_DIR = Path(__file__).parent / "lexicons"


@dataclass(frozen=True)
class Lexicon:
    lang: str
    increase: frozenset
    decrease: frozenset
    particles: dict
    neutral_pairs: frozenset      # (token lemma, head lemma) pairs ignored as polarity cues
    negation: frozenset
    negation_determiners: frozenset
    negation_nouns: frozenset
    hedge: frozenset

    def sign(self, token) -> int:
        """+1 / -1 if the token is an increase / decrease cue, else 0."""
        forms = {token.lower_, token.lemma_.lower()}
        if (token.lemma_.lower(), token.head.lemma_.lower()) in self.neutral_pairs:
            return 0
        inc, dec = bool(forms & self.increase), bool(forms & self.decrease)
        if inc and not dec:
            return 1
        if dec and not inc:
            return -1
        if token.dep_ == "prt" and token.lower_ in self.particles and self.sign(token.head) == 0:
            return self.particles[token.lower_]  # "drive up" is +1, but "slow down" is not +1 * -1
        return 0

    def is_hedge(self, token) -> bool:
        return token.lower_ in self.hedge or token.lemma_.lower() in self.hedge

    def is_negation(self, token) -> bool:
        return token.dep_ == "neg" or token.lower_ in self.negation


@lru_cache(maxsize=None)
def load_lexicon(lang: str = "en") -> Lexicon:
    path = LEXICON_DIR / f"{lang}.json"
    if not path.exists():
        raise ValueError(f"no lexicon for language {lang!r}; add {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    lex = Lexicon(
        lang=data["lang"],
        increase=frozenset(data["increase"]),
        decrease=frozenset(data["decrease"]),
        particles=dict(data.get("particles", {})),
        neutral_pairs=frozenset(tuple(p) for p in data.get("neutral_pairs", [])),
        negation=frozenset(data.get("negation", [])),
        negation_determiners=frozenset(data.get("negation_determiners", [])),
        negation_nouns=frozenset(data.get("negation_nouns", [])),
        hedge=frozenset(data.get("hedge", [])),
    )
    overlap = lex.increase & lex.decrease
    if overlap:
        raise ValueError(f"lexicon {lang!r} lists words as both increase and decrease: {sorted(overlap)}")
    return lex
