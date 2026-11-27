"""Entity resolution for graph nodes.

Pipeline (see ``EntityResolver.resolve``):

1. Normalize every phrase: lower case, lemmas, and stop words / punctuation stripped at the edges.
   English uses spaCy; Russian goes through a stub adapter (no lemmatization yet).
2. Merge phrases whose normal forms are identical.
3. Embed the distinct normal forms with ``paraphrase-multilingual-MiniLM-L12-v2`` (cached) and
   compare them by cosine similarity. Two thresholds, ``high`` and ``low``:

   * similarity >= high  -> merge (complete linkage, so one weak member blocks a merge);
   * low <= similarity < high -> ``uncertain``: kept as separate nodes joined by a MAYBE_SAME_AS link;
   * similarity < low -> different entities.

Embeddings alone are known to place antonyms close together ("price increase" / "price decrease"),
so a pair is never merged or even marked uncertain when its normal forms disagree on direction
(increase cue vs decrease cue, from ``src/lexicons/<lang>.json``) or on negation. Russian has no
lexicon yet, so this guard is inactive for Russian phrases.

Thresholds are read from ``data/entity_thresholds.json`` (written by
``scripts/tune_entity_thresholds.py``); the constants below are provisional fallbacks.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.lexicon import load_lexicon

EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS_PATH = ROOT / "data" / "entity_thresholds.json"
EMBEDDING_CACHE_PATH = ROOT / "data" / "raw" / "entity_embeddings.npz"   # data/raw is git-ignored
FALLBACK_HIGH, FALLBACK_LOW = 0.85, 0.65
UNCERTAIN_RELATION = "MAYBE_SAME_AS"

_CYRILLIC = re.compile(r"[Ѐ-ӿ]")
_WORD = re.compile(r"\w+(?:[-']\w+)*", re.UNICODE)


# ---- language adapters -----------------------------------------------------------------------
@dataclass(frozen=True)
class Tok:
    lower: str
    lemma: str
    is_stop: bool = False


def detect_lang(text: str) -> str:
    """'ru' if the text contains Cyrillic letters, else 'en'. Kazakh is not a supported language."""
    return "ru" if _CYRILLIC.search(text) else "en"


class EnglishAdapter:
    """spaCy tokens and lemmas (the model configured in ``src.preprocess``)."""

    def analyze(self, text: str) -> list[Tok]:
        from src.preprocess import get_nlp
        toks = []
        for t in get_nlp()(text):
            if t.is_punct or t.is_space:
                continue
            # Same correction as extract.phrase: the small model lemmatizes "taxes" as "taxis".
            lemma = "tax" if t.lower_ == "taxes" else t.lemma_.lower()
            toks.append(Tok(t.lower_, lemma, t.is_stop))
        return toks


class RussianAdapter:
    """STUB. Lower-cases and tokenizes with a regex; there is no lemmatization, so "засухи" and
    "засуха" stay different normal forms until a real adapter (e.g. ``ru_core_news_sm`` or
    pymorphy3) replaces ``analyze``. Only a short stop-word list is applied."""

    STOPWORDS = frozenset("и в во на с со к по о об от до для из за у а но или не же бы то это этот "
                          "эта эти тот та те".split())

    def analyze(self, text: str) -> list[Tok]:
        return [Tok(w, w, w in self.STOPWORDS) for w in (m.lower() for m in _WORD.findall(text))]


ADAPTERS = {"en": EnglishAdapter(), "ru": RussianAdapter()}


def _lexicon(lang: str):
    try:
        return load_lexicon(lang)
    except ValueError:      # no lexicon for this language yet
        return None


def _protected(tok: Tok, lang: str) -> bool:
    """Tokens that carry meaning although they are stop words ("no", "more", "less", "not")."""
    lex = _lexicon(lang)
    if lex is None:
        return False
    forms = {tok.lower, tok.lemma}
    return bool(forms & (lex.increase | lex.decrease | lex.negation | lex.negation_determiners))


@lru_cache(maxsize=None)
def normalize(text: str, lang: str | None = None) -> str:
    """Lower-cased lemma string with stop words stripped at both edges.

    Stop words that are direction or negation cues are kept, so "no price increase" and
    "price increase" stay different. A phrase made only of stop words keeps its lemmas.
    """
    lang = lang or detect_lang(text)
    if lang not in ADAPTERS:
        raise ValueError(f"no normalization adapter for language {lang!r}")
    toks = ADAPTERS[lang].analyze(text.strip())
    start, end = 0, len(toks)
    while start < end and toks[start].is_stop and not _protected(toks[start], lang):
        start += 1
    while end > start and toks[end - 1].is_stop and not _protected(toks[end - 1], lang):
        end -= 1
    kept = toks[start:end] or toks
    return " ".join(t.lemma for t in kept)


def conflicts(norm_a: str, norm_b: str) -> bool:
    """True if two normal forms point in opposite directions or differ in negation."""
    sign_a, neg_a = _cues(norm_a)
    sign_b, neg_b = _cues(norm_b)
    return sign_a * sign_b < 0 or neg_a != neg_b


def _cues(norm: str) -> tuple[int, bool]:
    lex = _lexicon(detect_lang(norm))
    if lex is None:
        return 0, False
    words = set(norm.split())
    inc, dec = bool(words & lex.increase), bool(words & lex.decrease)
    sign = 1 if inc and not dec else -1 if dec and not inc else 0
    return sign, bool(words & (lex.negation | lex.negation_determiners))


# ---- embeddings ------------------------------------------------------------------------------
class Embedder:
    """Sentence-transformers embeddings with an in-memory and an on-disk cache.

    ``encode_fn`` (list of str -> array) replaces the model; tests use it to stay offline. Vectors
    are L2-normalized, so a dot product is the cosine similarity. The cache key is the text, and the
    file is ignored if it was written by another model.
    """

    def __init__(self, model_name: str = EMBED_MODEL, cache_path=EMBEDDING_CACHE_PATH, encode_fn=None):
        self.model_name = model_name
        self.cache_path = Path(cache_path) if cache_path else None
        self._encode_fn = encode_fn
        self._model = None
        self._cache: dict[str, np.ndarray] = {}
        self.model_calls = 0     # number of texts actually sent to the model (cache misses)
        self._load()

    def _load(self):
        if not self.cache_path or not self.cache_path.exists():
            return
        with np.load(self.cache_path, allow_pickle=False) as data:
            if str(data["model"]) == self.model_name:
                self._cache = dict(zip(data["texts"].tolist(), data["vectors"]))

    def save(self):
        if not self.cache_path or not self._cache:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        texts = list(self._cache)
        np.savez(self.cache_path, model=self.model_name, texts=np.array(texts),
                 vectors=np.stack([self._cache[t] for t in texts]))

    def _encode(self, texts):
        if self._encode_fn is not None:
            return self._encode_fn(texts)
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model.encode(texts, show_progress_bar=False)

    def embed(self, texts) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vectors = np.asarray(self._encode(missing), dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)
            self._cache.update(zip(missing, vectors))
            self.model_calls += len(missing)
            self.save()
        return np.stack([self._cache[t] for t in texts]) if len(texts) else np.zeros((0, 0), np.float32)


# ---- resolution ------------------------------------------------------------------------------
def load_thresholds(path=THRESHOLDS_PATH) -> tuple[float, float]:
    """(high, low) from the tuning output, or the provisional fallbacks if it does not exist."""
    path = Path(path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return float(data["high"]), float(data["low"])
    return FALLBACK_HIGH, FALLBACK_LOW


@dataclass
class Resolution:
    mapping: dict[str, str]                                    # every input phrase -> node label
    uncertain: list[tuple[str, str, float]] = field(default_factory=list)   # (label, label, cosine)

    def clusters(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for phrase, label in self.mapping.items():
            groups.setdefault(label, []).append(phrase)
        return groups


class EntityResolver:
    """Resolve phrases to node labels. ``embedder=None`` runs the exact-match stage only."""

    def __init__(self, embedder: Embedder | None = None, high: float | None = None,
                 low: float | None = None):
        default_high, default_low = load_thresholds()
        self.embedder = embedder
        self.high = default_high if high is None else high
        self.low = default_low if low is None else low
        if not self.low <= self.high:
            raise ValueError(f"low ({self.low}) must not exceed high ({self.high})")

    def similarity(self, norm_a: str, norm_b: str) -> float:
        """Cosine similarity of two normal forms; -1.0 when they conflict (never mergeable)."""
        if norm_a == norm_b:
            return 1.0
        if conflicts(norm_a, norm_b):
            return -1.0
        vec = self.embedder.embed([norm_a, norm_b])
        return float(vec[0] @ vec[1])

    def resolve(self, phrases) -> Resolution:
        """Map phrases (repeats count as frequency) to canonical labels and find uncertain pairs.

        The label of a merged group is its most frequent member as written (ties: shorter, then
        alphabetical), so entities that are not merged keep their original string.
        """
        counts = Counter(phrases)
        # stage 1: exact match of the normal form
        groups: dict[str, list[str]] = {}
        for phrase in counts:
            groups.setdefault(normalize(phrase), []).append(phrase)
        norms = list(groups)
        clusters = [[n] for n in norms]          # clusters of normal forms
        uncertain_pairs: list[tuple[int, int, float]] = []

        # stage 2: embedding similarity between distinct normal forms
        if self.embedder is not None and len(norms) > 1:
            vectors = self.embedder.embed(norms)
            sim = vectors @ vectors.T
            n = len(norms)
            blocked = np.array([[conflicts(norms[i], norms[j]) for j in range(n)] for i in range(n)])
            sim = np.where(blocked, -1.0, sim)
            clusters = self._cluster(norms, sim)
            index = {norm: i for i, norm in enumerate(norms)}
            uncertain_pairs = self._uncertain(clusters, sim, index)

        label_of_norm: dict[str, str] = {}
        cluster_labels = []
        for cluster in clusters:
            members = [p for norm in cluster for p in groups[norm]]
            label = min(members, key=lambda p: (-counts[p], len(p), p))
            cluster_labels.append(label)
            for p in members:
                label_of_norm[normalize(p)] = label
        mapping = {p: label_of_norm[normalize(p)] for p in counts}
        uncertain = [(cluster_labels[a], cluster_labels[b], round(score, 4))
                     for a, b, score in uncertain_pairs]
        return Resolution(mapping, uncertain)

    def _cluster(self, norms, sim):
        """Greedy complete-linkage merging of pairs with similarity >= high, best pair first."""
        n = len(norms)
        members = {i: [i] for i in range(n)}
        owner = list(range(n))
        pairs = sorted(((sim[i, j], i, j) for i in range(n) for j in range(i + 1, n)
                        if sim[i, j] >= self.high), key=lambda p: (-p[0], p[1], p[2]))
        for _, i, j in pairs:
            a, b = owner[i], owner[j]
            if a == b:
                continue
            # complete linkage: every cross pair must itself reach the high threshold
            if all(sim[x, y] >= self.high for x in members[a] for y in members[b]):
                members[a] += members.pop(b)
                for x in members[a]:
                    owner[x] = a
        return [[norms[i] for i in sorted(ids)] for _, ids in sorted(members.items())]

    def _uncertain(self, clusters, sim, index):
        """Cluster pairs whose best cross similarity lies in [low, high) or that stayed apart under
        complete linkage; conflicting (antonym / negation) pairs score -1 and never qualify."""
        out = []
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                best = max(sim[index[x], index[y]] for x in clusters[a] for y in clusters[b])
                if best >= self.low:
                    out.append((a, b, float(best)))
        return out
