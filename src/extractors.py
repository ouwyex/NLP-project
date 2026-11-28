"""Three interchangeable extraction modes that return {(cause, effect)} sets.

rules  : hand-written spaCy dependency/connective rules (incl. cross-sentence "As a result," links)
model  : BiLSTM+attention span tagger (trained on synthetic data), applied per sentence
hybrid : rules first; the model is used only for sentences where the rules find nothing
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

from src.extract import (Relation, clause_relations, cross_sentence_relations, phrase,
                         verb_relations)
from src.polarity import analyze
from src.spans import decode, tokenize
from src.tagger import load_checkpoint, predict_tags

MODES = ("rules", "model", "tagger", "hybrid")  # "tagger" is the name used in the CLI for the BiLSTM model
DEFAULT_MODEL_PATH = Path("models/tagger.pt")


@lru_cache(maxsize=2)
def _load(path: str):
    return load_checkpoint(path)


def _normalize(text: str) -> str:
    from src.preprocess import parse
    return phrase(parse(text))


def rule_relations(sent, include_negated: bool = False):
    """(cause, effect, Attributes) for every rule match in one sentence.

    Relations the text denies ("does not cause", "no evidence that X causes Y") are dropped unless
    ``include_negated`` is set.
    """
    out = []
    for cause_toks, effect_toks in verb_relations(sent, include_negated) + clause_relations(sent):
        c, e = phrase(cause_toks), phrase(effect_toks)
        if c and e and c != e:
            attrs = analyze(cause_toks, effect_toks)
            if attrs.negated and not include_negated:
                continue
            out.append((c, e, attrs))
    return out


def rule_pairs(sent) -> set[tuple[str, str]]:
    return {(c, e) for c, e, _ in rule_relations(sent)}


def cross_relations(prev, sent, include_negated: bool = False):
    """Relations linking the previous sentence to this one ("As a result, ...", "Therefore, ...")."""
    out = []
    for cause_toks, effect_toks in cross_sentence_relations(prev, sent):
        c, e = phrase(cause_toks), phrase(effect_toks)
        if c and e and c != e:
            attrs = analyze(cause_toks, effect_toks)
            if attrs.negated and not include_negated:
                continue
            out.append((c, e, attrs))
    return out


def cross_pairs(prev, sent) -> set[tuple[str, str]]:
    return {(c, e) for c, e, _ in cross_relations(prev, sent)}


def _model_candidates(sent_text: str, model, vocab):
    """Yield (cause, effect, cause_chars, effect_chars): every predicted cause span paired with
    every predicted effect span in one sentence; the spans are (start, end) character offsets."""
    tokens, tags = predict_tags(model, vocab, sent_text)
    if not tokens:
        return
    spans = decode(tags)
    if not spans["C"] or not spans["E"]:
        return
    chars = tokenize(sent_text)

    def char_span(start, end):
        return chars[start][1], chars[end - 1][2]

    for cs, ce in spans["C"]:
        for es, ee in spans["E"]:
            cspan, espan = char_span(cs, ce), char_span(es, ee)
            c, e = _normalize(sent_text[cspan[0]:cspan[1]]), _normalize(sent_text[espan[0]:espan[1]])
            if c and e and c != e:
                yield c, e, cspan, espan


def model_pairs(sent_text: str, model, vocab) -> set[tuple[str, str]]:
    """Pair every predicted cause span with every predicted effect span in one sentence."""
    return {(c, e) for c, e, _, _ in _model_candidates(sent_text, model, vocab)}


def _tokens_in(doc, start: int, end: int):
    return [t for t in doc if t.idx >= start and t.idx + len(t) <= end]


def model_relations(sent_text: str, model, vocab, include_negated: bool = False):
    """Like ``model_pairs`` but with edge attributes, computed on a parse of the sentence."""
    candidates = list(_model_candidates(sent_text, model, vocab))
    if not candidates:
        return []
    from src.preprocess import parse
    doc = parse(sent_text)
    out = []
    for c, e, cspan, espan in candidates:
        attrs = analyze(_tokens_in(doc, *cspan), _tokens_in(doc, *espan))
        if attrs.negated and not include_negated:
            continue
        out.append((c, e, attrs))
    return out


def extract_relations_full(doc, mode: str = "rules", model_path: str | Path = DEFAULT_MODEL_PATH,
                           include_negated: bool = False) -> list[Relation]:
    """Unique relations with edge attributes (polarity, negated, hedged), in text order.

    Denied relations are dropped unless ``include_negated`` is set (graph building sets it so that
    the graph can record "X does not cause Y" instead of ignoring it).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "tagger":
        mode = "model"
    model = vocab = None
    if mode == "hybrid" and not Path(model_path).exists():
        # hybrid is rules first; without a tagger checkpoint it degrades to rules instead of failing
        warnings.warn(f"tagger checkpoint {model_path} not found; hybrid mode falls back to rules only")
        mode = "rules"
    if mode != "rules":
        model, vocab = _load(str(model_path))
    use_rules = mode in ("rules", "hybrid")
    seen, out = set(), []
    prev = None
    for sent in doc.sents:
        sent_text = sent.text.strip()
        from_rules, cross = {}, {}
        if use_rules:
            for c, e, attrs in rule_relations(sent, include_negated):
                from_rules.setdefault((c, e), attrs)
            for c, e, attrs in cross_relations(prev, sent, include_negated):
                cross.setdefault((c, e), attrs)
        found = dict(from_rules)
        if mode == "model" or (mode == "hybrid" and not from_rules and not cross):
            for c, e, attrs in model_relations(sent_text, model, vocab, include_negated):
                found.setdefault((c, e), attrs)
        # A cross-sentence pair is supported by both sentences, so cite both.
        cross_evidence = f"{prev.text.strip()} {sent_text}" if prev is not None else sent_text
        for pair in sorted(set(found) | set(cross)):
            if pair in seen:
                continue
            seen.add(pair)
            attrs = found[pair] if pair in found else cross[pair]
            out.append(Relation(pair[0], pair[1], sent_text if pair in found else cross_evidence,
                                attrs.polarity, attrs.negated, attrs.hedged))
        prev = sent
    return out


def extract_triples(doc, mode: str = "rules", model_path: str | Path = DEFAULT_MODEL_PATH):
    """Return unique (cause, effect, source_sentence) triples in text order."""
    return [(r.cause, r.effect, r.sentence) for r in extract_relations_full(doc, mode, model_path)]


def extract_pairs(doc, mode: str = "rules", model_path: str | Path = DEFAULT_MODEL_PATH) -> set[tuple[str, str]]:
    return {(c, e) for c, e, _ in extract_triples(doc, mode, model_path)}
