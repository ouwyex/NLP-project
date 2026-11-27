"""Token-level BIO labels for cause and effect spans.

Tags: O, B-C, I-C (cause), B-E, I-E (effect). Tokenization is a simple regex
so that character offsets from the synthetic data map exactly to tokens.
"""
import re

TAGS = ["O", "B-C", "I-C", "B-E", "I-E"]
TAG2ID = {t: i for i, t in enumerate(TAGS)}
ID2TAG = {i: t for t, i in TAG2ID.items()}

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """Return (token, start_char, end_char) triples."""
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def _find_char_span(text: str, phrase: str, taken: set[int]) -> tuple[int, int] | None:
    lower_text, lower_phrase = text.lower(), phrase.strip().lower()
    start = lower_text.find(lower_phrase)
    while start != -1:
        end = start + len(lower_phrase)
        if not any(i in taken for i in range(start, end)):
            return start, end
        start = lower_text.find(lower_phrase, start + 1)
    return None


def _tokens_in(tokens, start: int, end: int) -> list[int]:
    return [i for i, (_, s, e) in enumerate(tokens) if s >= start and e <= end]


def make_tags(text: str, cause: str, effect: str) -> list[str] | None:
    """BIO tags for a sentence with a verbatim cause and effect; None if unalignable."""
    tokens = tokenize(text)
    tags = ["O"] * len(tokens)
    taken: set[int] = set()
    for phrase, label in ((cause, "C"), (effect, "E")):
        span = _find_char_span(text, phrase, taken)
        if span is None:
            return None
        idx = _tokens_in(tokens, *span)
        if not idx:
            return None
        for k, i in enumerate(idx):
            tags[i] = f"{'B' if k == 0 else 'I'}-{label}"
        taken.update(range(span[0], span[1]))  # char positions already used
    return tags


def decode(tags: list[str]) -> dict[str, list[tuple[int, int]]]:
    """Return {'C': [(start, end_exclusive), ...], 'E': [...]} token spans."""
    spans: dict[str, list[tuple[int, int]]] = {"C": [], "E": []}
    current, start = None, 0
    for i, tag in enumerate(list(tags) + ["O"]):
        if tag == "O" or tag.startswith("B-") or (current and tag[2:] != current):
            if current is not None:
                spans[current].append((start, i))
                current = None
        if tag != "O" and current is None:
            current, start = tag[2:], i
    return spans
