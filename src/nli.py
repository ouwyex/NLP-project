"""Lexical NLI backend for sanity-checking a generated answer against its cited evidence.

This is NOT a trained NLI model. It is an offline, rule-based substitute: content-word
overlap between the claim and the evidence sentences, plus a check for a negation-cue
mismatch (using the existing lexicon, see ``src/lexicon.py``). It is meant as a cheap
guard against a generated answer that drifts from its cited evidence, not as a real
entailment classifier — it has no notion of synonymy, paraphrase, or negation scope.

``verify`` is the general entry point (claim string, evidence strings). ``verify_chain``
adapts a reasoning chain as returned by ``src.reasoning.find_chains`` (a dict with "path"
and "evidence") by rendering the same claim text ``src.generate.answer`` would use for it.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.lexicon import load_lexicon
from src.spans import tokenize

ENTRY = "entailment"
CONTRADICTION = "contradiction"
NEUTRAL = "neutral"

ENTAILMENT_THRESHOLD = 0.5    # fraction of claim content words also found in the evidence
CONTRADICTION_MIN_OVERLAP = 0.3  # below this, a negation mismatch is treated as unrelated, not contradicting

_STOPWORDS = frozenset({
    "a", "an", "the", "of", "to", "in", "on", "for", "by", "with", "is", "are", "was",
    "were", "be", "been", "being", "that", "this", "it", "as", "and", "or", "through",
})


def _content_words(text: str) -> frozenset[str]:
    return frozenset(
        token.lower() for token, _, _ in tokenize(text)
        if token.isalpha() and token.lower() not in _STOPWORDS
    )


def _has_negation_cue(text: str, lang: str) -> bool:
    lex = load_lexicon(lang)
    words = {token.lower() for token, _, _ in tokenize(text)}
    return bool(words & lex.negation)


@dataclass(frozen=True)
class NLIResult:
    label: str              # "entailment" | "contradiction" | "neutral"
    score: float            # fraction of claim content words also present in the evidence, in [0, 1]
    shared_words: frozenset[str]


def verify(claim: str, evidence: list[str], lang: str = "en") -> NLIResult:
    """Lexical overlap + negation-cue check between a claim and its evidence sentences.

    ``entailment`` if enough claim content words recur in the evidence and negation cues
    agree; ``contradiction`` if there is meaningful overlap but the claim and the evidence
    disagree on negation (e.g. the claim asserts a link the evidence denies); ``neutral``
    otherwise (not enough overlap to judge either way).
    """
    claim_words = _content_words(claim)
    if not claim_words:
        return NLIResult(NEUTRAL, 0.0, frozenset())
    evidence_words: set[str] = set()
    for sentence in evidence:
        evidence_words |= _content_words(sentence)
    shared = claim_words & evidence_words
    score = len(shared) / len(claim_words)

    claim_negated = _has_negation_cue(claim, lang)
    evidence_negated = any(_has_negation_cue(sentence, lang) for sentence in evidence)
    if claim_negated != evidence_negated and score >= CONTRADICTION_MIN_OVERLAP:
        return NLIResult(CONTRADICTION, score, shared)
    if score >= ENTAILMENT_THRESHOLD:
        return NLIResult(ENTRY, score, shared)
    return NLIResult(NEUTRAL, score, shared)


def _chain_claim(chain: dict) -> str:
    """Render the same claim text ``src.generate.answer`` uses for a single chain."""
    path = chain["path"]
    if len(path) == 2:
        return f"{path[0]} directly causes {path[1]}."
    middle = ", ".join(path[1:-1])
    return f"{path[0]} indirectly causes {path[-1]}, through {middle}."


def verify_chain(chain: dict, lang: str = "en") -> NLIResult:
    """Verify the claim ``generate.answer`` would render for one reasoning chain
    against that chain's own cited evidence sentences."""
    evidence = [sentence for sources in chain["evidence"] for sentence in sources]
    return verify(_chain_claim(chain), evidence, lang=lang)
