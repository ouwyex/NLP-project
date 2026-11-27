"""Inference adapter for the Kaggle XLM-R LoRA cause/effect tagger.

The public API returns the same pair shape consumed by
``eval.evaluate_extraction.evaluate_predictions``: ``[(cause, effect), ...]``.
Token boundaries match ``notebooks/train_xlmr_lora.ipynb``: words and punctuation
are tokenized separately before being passed to the fast tokenizer.
"""
from __future__ import annotations

from pathlib import Path
import json
import re

import torch
from peft import PeftModel
from transformers import AutoModelForTokenClassification, AutoTokenizer

LABELS = ["O", "B-CAUSE", "I-CAUSE", "B-EFFECT", "I-EFFECT"]
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _spans(tags: list[str]) -> dict[str, list[tuple[int, int]]]:
    """BIO decode, then merge adjacent same-type spans with no gap between them.

    The model (see ``README.md`` in the adapter folder) is a token classifier, not a true
    sequence tagger with a transition constraint, so it sometimes predicts a repeated ``B-``
    instead of ``I-`` inside what is clearly one phrase (e.g. "Heavy"/B-CAUSE "rain"/B-CAUSE
    instead of "Heavy"/B-CAUSE "rain"/I-CAUSE). Standard BIO decoding would then split one
    phrase into two one-word spans, which fragments the extracted cause/effect and inflates
    both false positives and false negatives. Merging contiguous same-type spans is a
    heuristic fix for this specific failure mode; it would be wrong for a model that reliably
    uses B- to mark genuinely separate mentions, which is not the case here (see
    ``results/extraction_comparison.json`` span-boundary errors).
    """
    result = {"CAUSE": [], "EFFECT": []}
    active = None
    start = 0
    for i, tag in enumerate(tags + ["O"]):
        if tag == "O" or tag.startswith("B-") or (active and tag[2:] != active):
            if active:
                result[active].append((start, i))
                active = None
        if tag.startswith(("B-", "I-")):
            kind = tag[2:]
            if active is None:
                active, start = kind, i
    for kind, spans in result.items():
        merged: list[tuple[int, int]] = []
        for s, e in spans:
            if merged and merged[-1][1] == s:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
        result[kind] = merged
    return result


class ModelTagger:
    def __init__(self, adapter_path: str | Path, model_name: str | None = None,
                 device: str | None = None, max_length: int = 256):
        self.path = Path(adapter_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, use_fast=True)
        base = model_name
        adapter_config = self.path / "adapter_config.json"
        if base is None and adapter_config.exists():
            base = json.loads(adapter_config.read_text(encoding="utf-8")).get("base_model_name_or_path")
        base = base or self.tokenizer.name_or_path
        model = AutoModelForTokenClassification.from_pretrained(
            base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
            label2id={v: k for k, v in enumerate(LABELS)})
        self.model = PeftModel.from_pretrained(model, self.path).to(self.device).eval()

    @torch.inference_mode()
    def predict_tags(self, text: str) -> tuple[list[tuple[str, int, int]], list[str]]:
        words, tags, _ = self.predict_tags_scored(text)
        return words, tags

    @torch.inference_mode()
    def predict_tags_scored(self, text: str):
        """Like ``predict_tags`` plus the softmax probability of the chosen tag for every word."""
        words = [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
        if not words:
            return [], [], []
        enc = self.tokenizer([w[0] for w in words], is_split_into_words=True,
                             return_tensors="pt", truncation=True, max_length=self.max_length)
        word_ids = enc.word_ids(batch_index=0)
        inputs = {k: v.to(self.device) for k, v in enc.items()}
        probs = self.model(**inputs).logits.softmax(-1)[0]
        conf, pred = probs.max(-1)
        pred, conf = pred.tolist(), conf.tolist()
        tags = ["O"] * len(words)
        confs = [1.0] * len(words)
        seen = set()
        for j, word_id in enumerate(word_ids):
            if word_id is not None and word_id not in seen:
                tags[word_id] = LABELS[pred[j]]
                confs[word_id] = conf[j]
                seen.add(word_id)
        return words, tags, confs

    def extract_pairs(self, text: str) -> list[tuple[str, str]]:
        words, tags = self.predict_tags(text)
        spans = _spans(tags)
        def phrase(span):
            return text[words[span[0]][1]:words[span[1] - 1][2]].strip()
        pairs = {(phrase(c), phrase(e)) for c in spans["CAUSE"] for e in spans["EFFECT"]}
        return sorted((c, e) for c, e in pairs if c and e and c.casefold() != e.casefold())

    def extract_scored_pairs(self, text: str) -> list[tuple[str, str, float]]:
        """(cause, effect, confidence) for every predicted cause span x effect span.

        Span confidence = mean softmax probability of the predicted tags inside the span; pair
        confidence = the smaller of the cause and effect span confidences. Phrases are surface text.
        """
        words, tags, confs = self.predict_tags_scored(text)
        spans = _spans(tags)

        def phrase(span):
            return text[words[span[0]][1]:words[span[1] - 1][2]].strip()

        def conf(span):
            return sum(confs[span[0]:span[1]]) / (span[1] - span[0])

        best: dict[tuple[str, str], float] = {}
        for c in spans["CAUSE"]:
            for e in spans["EFFECT"]:
                pc, pe = phrase(c), phrase(e)
                if pc and pe and pc.casefold() != pe.casefold():
                    best[(pc, pe)] = max(best.get((pc, pe), 0.0), min(conf(c), conf(e)))
        return sorted((c, e, v) for (c, e), v in best.items())

    def predict_records(self, records: list[dict]) -> list[list[tuple[str, str]]]:
        """Return predictions aligned with eval records containing a ``text`` field."""
        return [self.extract_pairs(record["text"]) for record in records]

