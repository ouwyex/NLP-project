"""Edge attributes of an extracted relation: polarity, negation and hedging.

All cues come from the language lexicon (``src/lexicons/<lang>.json``, see ``src/lexicon.py``).

polarity
    +1 if the relation strengthens / raises the effect, -1 if it weakens / lowers it, 0 if unknown.
    It is the product of the signs of all increase/decrease cues found in

    * the linking words (the verb and particles between cause and effect: "reduces", "drives up"),
    * the words of the effect phrase ("leads to higher prices", "causes crop failure").

    Words of the cause phrase are ignored ("Higher taxes reduce spending" is -1, not +1 * -1).
    Two negative cues multiply to +1 ("reduces crop failure"): the effect is described as a decline
    and the verb reverses it. No cue at all gives 0. Negation does NOT change the sign: the
    attribute describes the stated relation, and ``negated`` says that the text denies it.

negated
    True if the text denies the relation: a negation token ("not", "n't", "never", "cannot")
    attached to the relation's verbs, or "no evidence/proof/... that" governing the clause.

hedged
    True if the relation is qualified by "may", "might", "could", "possibly", "is likely to", ...
    attached to the relation's verbs or governing the clause.

Scope: a cue counts only if it is syntactically tied to the relation (its head is inside the span
from the first to the last token of cause and effect, or it governs that span without crossing a
coordination), so "Rain does not cause floods, but drought causes famine" negates only the first
relation. Sentences with several relations share their linking words only inside each span.
Known limitation: the cues depend on the spaCy parse of the sentence.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.lexicon import Lexicon, load_lexicon


@dataclass(frozen=True)
class Attributes:
    polarity: int = 0
    negated: bool = False
    hedged: bool = False


def _governors(tokens, exclude: set) -> set:
    """Ancestors of the tokens that are not in ``exclude``; stops climbing at a coordination or a
    relative clause (the main clause's negation or hedge does not reach into "which was triggered by ...")."""
    found = set()
    for tok in tokens:
        cur = tok
        while cur.head.i != cur.i and cur.dep_ not in ("conj", "relcl"):
            cur = cur.head
            if cur.i not in exclude:
                found.add(cur.i)
    return found


def analyze(cause_toks, effect_toks, lexicon: Lexicon | None = None) -> Attributes:
    """Compute polarity, negated and hedged for one (cause, effect) token pair.

    ``cause_toks`` may be empty or belong to another sentence (cross-sentence relations); then the
    scope is the effect's sentence from its start to the end of the effect.
    """
    effect_toks = list(effect_toks)
    if not effect_toks:
        return Attributes()
    lex = lexicon or load_lexicon("en")
    doc = effect_toks[0].doc
    sent = effect_toks[0].sent
    in_sent = lambda t: sent.start <= t.i < sent.end  # noqa: E731
    cause_idx = {t.i for t in cause_toks if in_sent(t)}
    effect_idx = {t.i for t in effect_toks if in_sent(t)}

    relation_idx = cause_idx | effect_idx
    lo = min(relation_idx) if cause_idx else sent.start
    hi = max(relation_idx)
    span = [doc[i] for i in range(lo, hi + 1)]
    span_idx = {t.i for t in span}
    # Climb from the linking and effect tokens only: the cause phrase may sit in a main clause
    # whose negation or hedge must not leak into a relative clause ("Drought, which causes ...").
    governors = _governors([t for t in span if t.i not in cause_idx], span_idx)

    linking = [t for t in span if t.i not in relation_idx and not t.is_punct]
    cues = [lex.sign(t) for t in linking] + [lex.sign(t) for t in effect_toks if in_sent(t)]
    cues = [c for c in cues if c]
    polarity = 0
    if cues:
        polarity = 1
        for c in cues:
            polarity *= c

    def tied(tok) -> bool:
        """The cue belongs to this relation, not to the cause phrase or another clause."""
        if tok.i in cause_idx or tok.head.i in cause_idx:
            return False
        return (tok.i in governors or tok.head.i in span_idx or tok.head.i in governors)

    negated = hedged = False
    for tok in sent:
        if lex.is_negation(tok) and tied(tok):
            negated = True
        elif tok.lower_ in lex.negation_determiners and tok.head.lemma_.lower() in lex.negation_nouns:
            # "no evidence that X causes Y": the noun must govern the relation's clause
            if tok.head.i in governors:
                negated = True
        if lex.is_hedge(tok) and tied(tok):
            hedged = True
    return Attributes(polarity, negated, hedged)
