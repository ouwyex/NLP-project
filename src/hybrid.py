"""Precision-first hybrid: rule pairs are kept as they are; the model only adds pairs that no rule pair
already covers and whose confidence reaches a threshold.

"Covered" uses the ``overlap`` criterion of ``eval.evaluate_extraction`` (shared tokens / longer phrase
>= 0.5 on both cause and effect), so a model pair that is a boundary variant of a rule pair is not added.
Added model pairs are also de-duplicated among themselves (highest confidence wins).
"""
from __future__ import annotations

from eval.evaluate_extraction import overlap_match


def combine(rule_pairs, scored_model_pairs, threshold: float) -> list[tuple[str, str]]:
    """rule_pairs: [(cause, effect)]; scored_model_pairs: [(cause, effect, confidence)], phrases
    normalized the same way as the rule pairs. Returns rule pairs followed by the accepted model pairs."""
    out = [tuple(p) for p in rule_pairs]
    kept = list(out)
    for c, e, conf in sorted(scored_model_pairs, key=lambda x: -x[2]):
        if conf < threshold or any(overlap_match((c, e), k) for k in kept):
            continue
        kept.append((c, e))
        out.append((c, e))
    return out
