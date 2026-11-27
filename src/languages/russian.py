"""Russian adapter: spaCy ``ru_core_news_sm`` plus marker-driven causal extraction.

Two modes, chosen with ``use_parser``:

* ``use_parser=True`` (default): the dependency parse refines the spans (subject, object, the noun
  governed by a preposition; conjuncts become separate pairs) and scopes negation and hedging.
  Whenever the parse does not give the expected structure, the marker-only spans are used.
* ``use_parser=False`` ("marker-only fallback"): no syntactic parsing at all (parser and NER are not
  loaded). Cause and effect are the text on the two sides of a causal marker, cut at commas and
  subordinators. The tagger / lemmatizer are still used to recognize marker forms
  (привёл / привела / привели к ...) and for the animacy guard.

Markers (matched by lemma or form, so inflected forms work):

* verbs, cause = subject, effect = object or "к" complement: приводить (привести) к, вызывать
  (вызвать), повлечь, спровоцировать, порождать, обусловить (active);
* passive, effect = subject, cause = instrumental: обусловлен, вызван, спровоцирован;
* noun predicate: "X является причиной Y" (also был / стал / служит причиной);
* prepositions, cause = complement, effect = the main clause: из-за, вследствие, в результате
  (+ genitive), благодаря; also before "того, что" ("из-за того, что ...");
* forward connectives, cause = clause before, effect = clause after: поэтому, следовательно,
  "в результате этого / чего". At the start of a sentence they link it to the previous sentence.

Conservative on purpose: questions are skipped, and "вызывать" / "приводить" are ignored when the
subject is a person ("Он вызвал врача").
Known limits: no coreference; a sentence-initial "Поэтому" takes the previous sentence's effect (or
the whole previous clause) as the cause; comma-less fronted prepositions ("Из-за засухи цены
выросли") are split heuristically in marker-only mode.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

from src.extract import Relation
from src.languages.base import LanguageAdapter
from src.lexicon import load_lexicon
from src.polarity import analyze

DEFAULT_MODEL = "ru_core_news_sm"
ENV_MODEL = "CAUSAL_ENGINE_SPACY_MODEL_RU"

LEAD_LEMMAS = {"приводить", "привести"}
LEAD_STEMS = ("привод", "привед", "привел")
DIRECT_LEMMAS = {"вызывать", "вызвать", "повлечь", "спровоцировать", "порождать", "породить",
                 "обусловить", "обусловливать", "обуславливать"}
DIRECT_STEMS = ("вызыва", "вызва", "повлек", "повлеч", "спровоц", "порожд", "обуслов", "обуслав")
PASSIVE_RE = re.compile(r"^(вызван|спровоцирован|обусловлен|порожден)(а|о|ы|ный|ная|ное|ные)?$")
# Influence verbs (added after the first ru_test run, see REPORT note in the commit/summary): the
# subject must not be a person, "свой/его/её/их" before the object means an agent acting on its own
# thing ("Компания сократила свой штат"). Direction comes from the polarity lexicon.
INFLUENCE_LEMMAS = {"ускорить", "ускорять", "замедлить", "замедлять", "повредить", "повреждать",
                    "снизить", "снижать", "повысить", "повышать", "сократить", "сокращать",
                    "уменьшить", "уменьшать", "увеличить", "увеличивать", "усилить", "усиливать",
                    "ослабить", "ослаблять", "ухудшить", "ухудшать", "улучшить", "улучшать",
                    "удешевить", "удорожить", "сдержать", "сдерживать", "уплотнить", "уничтожить"}
# The effect is the rest of the clause: "X вынудило магазины закупать импорт", "X помогло сохранить Y".
CLAUSE_LEMMAS = {"вынудить", "вынуждать", "побудить", "побуждать", "помочь", "помогать",
                 "мешать", "помешать", "задержать", "задерживать"}
ON_LEMMAS = {"отразиться", "сказаться"}      # "X отразились на Y"
OWN_LEMMAS = {"свой", "его", "ее", "их"}
COPULA_LEMMAS = {"являться", "быть", "стать", "служить", "оказаться"}
SUBORDINATORS = {"что", "чтобы", "если", "когда", "хотя", "пока"}
BOUNDARY = {",", ";", ":", "—", "–", "(", ")"}
PERSON_PRONOUNS = {"я", "ты", "он", "она", "мы", "вы", "они"}
TRAILING_LEMMAS = {"мочь", "быть", "стать", "должный", "способный", "начать"}
DROP_POS = {"PUNCT", "SPACE", "ADP", "CCONJ", "SCONJ", "SYM", "X"}

# Lower-cased surface tokens ("ё" written as "е"); "из-за" is one or three tokens in spaCy.
PREP_BACKWARD = [("в", "результате"), ("из", "-", "за"), ("из-за",), ("вследствие",), ("благодаря",)]
FORWARD = [("в", "результате", "этого"), ("в", "результате", "чего"), ("следовательно",), ("поэтому",)]
VERB_MARKERS = [("приводить", "к"), ("вызывать",), ("повлечь",), ("спровоцировать",), ("порождать",),
                ("обусловить",), ("быть", "причиной"), ("являться", "причиной")]


def _w(tok) -> str:
    return tok.lower_.replace("ё", "е")


@lru_cache(maxsize=None)
def _pymorphy_lemma(word: str) -> str | None:
    try:
        import pymorphy3
        return pymorphy3.MorphAnalyzer().parse(word)[0].normal_form
    except Exception:       # pymorphy3 is optional here: spaCy's lemma is used as is
        return None


@lru_cache(maxsize=None)
def _is_person_name(word: str) -> bool:
    """pymorphy3 knows the word as a first name, surname or patronymic."""
    try:
        import pymorphy3
        return any({"Name", "Surn", "Patr"} & set(p.tag.grammemes)
                   for p in pymorphy3.MorphAnalyzer().parse(word)[:3])
    except Exception:
        return False


def _lemma(tok) -> str:
    """spaCy lemma (ё -> е). The rule-based Russian lemmatizer leaves some oblique nouns
    unchanged ("неурожаю"); for those the pymorphy3 normal form is used."""
    lemma = tok.lemma_.lower().replace("ё", "е")
    morph = tok.morph
    if tok.pos_ == "NOUN" and lemma == tok.lower_ and ("Nom" not in morph.get("Case") or "Plur" in morph.get("Number")):
        lemma = (_pymorphy_lemma(lemma) or lemma).replace("ё", "е")
    return lemma


def _match(words, i, markers) -> int:
    for m in markers:
        if tuple(words[i:i + len(m)]) == m:
            return len(m)
    return 0


@lru_cache(maxsize=4)
def _load_nlp(model_name: str, use_parser: bool):
    import spacy
    try:
        nlp = spacy.load(model_name) if use_parser else spacy.load(model_name, exclude=["parser", "ner"])
    except OSError as exc:
        raise RuntimeError(f"spaCy model '{model_name}' is not installed. Install it with: "
                           f"python -m spacy download {model_name}") from exc
    if "parser" not in nlp.pipe_names:      # punctuation-based sentence boundaries without a parser
        nlp.add_pipe("sentencizer", first=True)   # (the statistical senter splits "Из-за" in two)
    return nlp


class RussianAdapter(LanguageAdapter):
    lang = "ru"

    def __init__(self, use_parser: bool = True, model_name: str | None = None):
        self.use_parser = use_parser
        self.model_name = model_name or os.getenv(ENV_MODEL, DEFAULT_MODEL)

    # ---- core operations -------------------------------------------------------------------
    @property
    def nlp(self):
        return _load_nlp(self.model_name, self.use_parser)

    def tokenize(self, text):
        return [t.text for t in self.nlp.make_doc(text)]

    def lemmatize(self, text):
        return [_lemma(t) for t in self.nlp(text) if not t.is_punct and not t.is_space]

    def parse(self, text):
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text.strip():
            raise ValueError("text must not be empty")
        return self.nlp(text)

    def causal_markers(self):
        return {"backward": list(PREP_BACKWARD), "forward": list(FORWARD),
                "verbs": list(VERB_MARKERS), "passive": [("обусловлен",), ("вызван",)]}

    def polarity_lexicon(self):
        return load_lexicon("ru")

    def phrase(self, tokens) -> str:
        """Lemma string of the tokens: punctuation, prepositions and conjunctions are dropped,
        the negation "не" is kept."""
        uniq = {t.i: t for t in tokens}
        return " ".join(_lemma(uniq[i]) for i in sorted(uniq)
                        if not uniq[i].is_punct and uniq[i].pos_ not in DROP_POS)

    def normalize(self, text):
        return self.phrase(self.nlp(text.strip()))

    def noun_phrases(self, doc):
        """Runs of nouns with their adjectives / prepositions, lemmatized (spaCy has no
        ``noun_chunks`` iterator for Russian)."""
        phrases, run = [], []

        def flush():
            if any(t.pos_ in ("NOUN", "PROPN") for t in run):
                text = self.phrase(run)
                if text:
                    phrases.append(text)
            run.clear()

        for t in doc:
            if t.pos_ in ("NOUN", "PROPN", "ADJ", "NUM") or (t.pos_ == "ADP" and run):
                run.append(t)
            else:
                flush()
        flush()
        return phrases

    # ---- extraction ------------------------------------------------------------------------
    def extract_relations(self, doc, include_negated=False, mode="rules", model_path=None):
        if mode != "rules":
            raise ValueError(f"the Russian adapter supports only the 'rules' extractor, got {mode!r}")
        lex = self.polarity_lexicon()
        relations, seen = [], set()
        prev, prev_effects = None, []
        for sent in doc.sents:
            sentence = sent.text.strip()
            local, cross = self._sentence_pairs(sent, prev, prev_effects)
            effects_here = []
            candidates = [(c, e, False) for c, e in local] + [(c, e, True) for c, e in cross]
            for cause_toks, effect_toks, is_cross in candidates:
                cause, effect = self.phrase(cause_toks), self.phrase(effect_toks)
                if not cause or not effect or cause == effect or (cause, effect) in seen:
                    continue
                attrs = analyze(cause_toks, effect_toks, lex)
                if attrs.negated and not include_negated:
                    continue
                seen.add((cause, effect))
                evidence = f"{prev.text.strip()} {sentence}" if is_cross else sentence
                relations.append(Relation(cause, effect, evidence, attrs.polarity, attrs.negated, attrs.hedged))
                if not is_cross:
                    effects_here.append(effect_toks)
            prev, prev_effects = sent, effects_here
        return relations

    # -- span helpers --
    @staticmethod
    def _is_animate(toks) -> bool:
        """The head noun of a span (its last noun or pronoun) is a person or animal."""
        for t in reversed(toks):
            if t.pos_ == "PRON":
                return _lemma(t) in PERSON_PRONOUNS
            if t.pos_ == "NOUN":
                return "Anim" in t.morph.get("Animacy")
            if t.pos_ == "PROPN":   # the tagger calls capitalized sentence-initial nouns "Anim PROPN"
                return t.ent_type_ == "PER" or _is_person_name(t.lower_)
        return False

    @staticmethod
    def _trim(toks, trailing=False):
        toks = list(toks)
        while toks and (toks[0].is_punct or toks[0].pos_ == "CCONJ"):
            toks.pop(0)
        while toks and toks[-1].is_punct:
            toks.pop()
        if trailing:   # "Нехватка влаги может" -> "Нехватка влаги"
            while toks and (toks[-1].pos_ in ("ADV", "PART", "AUX") or _lemma(toks[-1]) in TRAILING_LEMMAS):
                toks.pop()
        return toks

    def _left(self, toks, end, trailing=True):
        """The clause that ends before ``end``: cut after the last subordinator and comma."""
        left = list(toks[:end])
        for k in range(len(left) - 1, -1, -1):
            if _w(left[k]) in SUBORDINATORS:
                left = left[k + 1:]
                break
        for k in range(len(left) - 1, -1, -1):
            if left[k].text in BOUNDARY:
                if any(not t.is_punct for t in left[k + 1:]):
                    left = left[k + 1:]
                break
        return self._trim(left, trailing)

    def _right(self, toks, start, to_end=False):
        right = []
        for t in toks[start:]:
            if not to_end and t.text in BOUNDARY:
                break
            right.append(t)
        return self._trim(right)

    @staticmethod
    def _skip_that(words, i):
        """Index after "того, что" / "тому, что" starting at i, or None."""
        if i < len(words) and words[i] in ("того", "тому"):
            j = i + 1
            if j < len(words) and words[j] == ",":
                j += 1
            if j < len(words) and words[j] == "что":
                return j + 1
        return None

    @staticmethod
    def _groups(head):
        """Phrases headed by ``head`` and its conjuncts (coordination gives separate phrases)."""
        out = []
        for h in (head, *head.conjuncts):
            skip = set()
            for c in h.children:
                if c.dep_ in ("conj", "cc", "acl:relcl"):
                    skip.update(t.i for t in c.subtree)
            out.append([t for t in h.subtree if t.i not in skip])
        return out

    def _subject(self, verb):
        for cand in (verb, verb.head if verb.dep_ in ("xcomp", "conj") else None):
            if cand is not None:
                subj = [c for c in cand.children if c.dep_ == "nsubj"]
                if subj:
                    return subj[0]
        return None

    # -- the sentence matcher --
    def _sentence_pairs(self, sent, prev, prev_effects):
        toks = list(sent)
        if not toks or sent.text.strip().endswith("?"):
            return [], []
        words = [_w(t) for t in toks]
        lead = next((k for k, t in enumerate(toks) if not t.is_punct), 0)
        local, cross = [], []
        i = 0
        while i < len(toks):
            n = _match(words, i, FORWARD)
            if n:
                effect = self._trim(toks[i + n:])
                if i == lead:
                    cause = self._cross_cause(prev, prev_effects)
                    if cause and len(effect) >= 2:
                        cross.append((cause, effect))
                else:
                    # chain: "A приводит к B, поэтому C" -> B causes C
                    prior = [e for _, e in local if e[-1].i < toks[i].i]
                    cause = prior[-1] if prior else self._left(toks, i)
                    if cause and effect:
                        local.append((cause, effect))
                i += n
                continue
            n = _match(words, i, PREP_BACKWARD)
            if n:
                pair = self._prep_pair(toks, words, i, n, lead)
                if pair:
                    local.append(pair)
                i += n
                continue
            local.extend(self._verb_pairs(toks, words, i))
            i += 1
        return local, cross

    @staticmethod
    def _cross_cause(prev, prev_effects):
        if prev is None or prev.text.strip().endswith("?"):
            return []
        return prev_effects[-1] if prev_effects else [t for t in prev if not t.is_punct]

    def _pair_or_none(self, cause, effect):
        cause, effect = self._trim(cause), self._trim(effect)
        return (cause, effect) if cause and effect else None

    def _prep_pair(self, toks, words, i, n, lead):
        after, clause = i + n, False
        skipped = self._skip_that(words, after)
        if skipped is not None:
            after, clause = skipped, True
        head = None if clause else self._prep_head(toks, i, n)
        if i != lead:                        # "Цены выросли из-за засухи."
            effect = self._left(toks, i)
            cause = self._right(toks, after)
            if head is not None:
                cause = self._trim(t for t in head.subtree if t.i >= toks[0].i + after)
            return (cause, effect) if cause and effect else None
        # fronted: "Из-за засухи, цены выросли." / "Из-за засухи цены выросли."
        if head is not None and after < len(toks):
            end = max(t.i for t in head.subtree) - toks[0].i + 1
            if end > after:
                return self._pair_or_none(toks[after:end], toks[end:])
        comma = next((k for k in range(after, len(toks)) if toks[k].text == ","), None)
        if comma is not None:
            return self._pair_or_none(toks[after:comma], toks[comma + 1:])
        if clause:
            return None
        end = self._np_end(toks, after)
        return self._pair_or_none(toks[after:end], toks[end:])

    @staticmethod
    def _np_end(toks, start):
        """Marker-only guess where a comma-less fronted prepositional phrase ends: before a verb,
        or before a nominative noun that follows a complete noun phrase."""
        seen_noun = False
        for k in range(start, len(toks)):
            t = toks[k]
            if t.pos_ in ("VERB", "AUX"):
                return k
            if t.pos_ in ("NOUN", "PROPN", "PRON"):
                if seen_noun and "Nom" in t.morph.get("Case") and toks[k - 1].pos_ not in ("ADP", "ADJ"):
                    return k
                seen_noun = True
        return len(toks)

    def _prep_head(self, toks, i, n):
        """With a parse: the noun governed by the marker preposition; None in marker-only mode."""
        if not self.use_parser:
            return None
        last = toks[i + n - 1]
        if _w(last) == "результате":
            kids = [c for c in last.children if c.dep_ == "nmod"]
            return kids[0] if kids else None
        head = last.head
        return head if head.i != last.i and head.pos_ in ("NOUN", "PROPN") else None

    def _verb_pairs(self, toks, words, i):
        tok = toks[i]
        form, lemma = words[i], _lemma(tok)
        if tok.pos_ == "NOUN" and form.startswith("причин"):
            cop = next((k for k in range(max(0, i - 2), i) if _lemma(toks[k]) in COPULA_LEMMAS), None)
            return self._cause_noun_pairs(toks, words, i, cop) if cop is not None else []
        if tok.pos_ not in ("VERB", "AUX", "ADJ"):
            return []
        if PASSIVE_RE.match(form):
            return self._passive_pairs(toks, i)
        if tok.pos_ == "ADJ":
            return []
        if tok.pos_ == "VERB" and lemma in INFLUENCE_LEMMAS:
            return self._direct_pairs(toks, i, own_guard=True)
        if tok.pos_ == "VERB" and lemma in CLAUSE_LEMMAS:
            return self._direct_pairs(toks, i, clause=True)
        if tok.pos_ == "VERB" and lemma in ON_LEMMAS:
            return self._on_pairs(toks, words, i)
        if lemma in LEAD_LEMMAS or (tok.pos_ == "VERB" and form.startswith(LEAD_STEMS)):
            return self._lead_pairs(toks, words, i)
        if lemma in DIRECT_LEMMAS or (tok.pos_ == "VERB" and form.startswith(DIRECT_STEMS)):
            return self._direct_pairs(toks, i)
        return []

    def _causes(self, toks, i):
        """Cause phrases of the verb at i: the parsed subject (with conjuncts) or the clause to its left."""
        if self.use_parser:
            subj = self._subject(toks[i])
            if subj is not None:
                return self._groups(subj)
        left = self._left(toks, i)
        return [left] if left else []

    def _lead_pairs(self, toks, words, i):
        k = next((j for j in range(i + 1, min(len(toks), i + 5)) if words[j] == "к"), None)
        if k is None or any(toks[j].text in BOUNDARY for j in range(i + 1, k)):
            return []
        causes = self._causes(toks, i)
        if not causes or self._is_animate(causes[0]):
            return []
        skipped = self._skip_that(words, k + 1)
        if skipped is not None:
            effects = [self._right(toks, skipped, to_end=True)]
        else:
            head = toks[k].head if self.use_parser and toks[k].head.i != toks[k].i else None
            if head is not None and head.pos_ in ("NOUN", "PROPN"):
                effects = self._groups(head)
            else:
                effects = [self._right(toks, k + 1)]
        return [(c, e) for c in causes for e in map(self._trim, effects) if c and e]

    def _direct_pairs(self, toks, i, own_guard=False, clause=False):
        causes = self._causes(toks, i)
        if not causes or self._is_animate(causes[0]):
            return []
        effects = []
        if self.use_parser and not clause:
            for c in toks[i].children:
                if c.dep_ == "obj":
                    effects += self._groups(c)
        if not effects:
            effects = [self._right(toks, i + 1)]
        if own_guard:       # needs a direct object that is not the agent's own
            if not effects or not effects[0] or any(_lemma(t) in OWN_LEMMAS for t in effects[0][:2]):
                return []
            if self.use_parser and not any(c.dep_ == "obj" for c in toks[i].children):
                return []
        if clause and (not effects or len(effects[0]) < 2):
            return []
        return [(c, e) for c in causes for e in map(self._trim, effects) if c and e]

    def _on_pairs(self, toks, words, i):
        """"Расходы отразились на ценниках": the effect is the "на" complement."""
        k = next((j for j in range(i + 1, min(len(toks), i + 4)) if words[j] == "на"), None)
        if k is None:
            return []
        causes = self._causes(toks, i)
        if not causes or self._is_animate(causes[0]):
            return []
        effect = self._right(toks, k + 1)
        return [(c, effect) for c in causes if c and effect]

    def _passive_pairs(self, toks, i):
        """"Рост цен обусловлен засухой": the subject is the effect, the instrumental the cause."""
        effect = None
        if self.use_parser:
            subj = [c for c in toks[i].children if c.dep_ == "nsubj:pass"]
            if subj:
                effect = self._trim([t for g in self._groups(subj[0]) for t in g], True)
        if not effect:
            effect = self._left(toks, i)
        causes = []
        if self.use_parser:
            for c in toks[i].children:
                if c.dep_ == "obl" and not any(g.dep_ == "case" for g in c.children):
                    causes += self._groups(c)
        if not causes:
            right = self._right(toks, i + 1)
            causes = [right] if right else []
        return [(c, effect) for c in causes if c and effect]

    def _cause_noun_pairs(self, toks, words, i, cop):
        """"Засуха является причиной неурожая"."""
        cause = self._left(toks, cop)
        skipped = self._skip_that(words, i + 1)
        if skipped is not None:
            effect = self._right(toks, skipped, to_end=True)
        else:
            effect = self._right(toks, i + 1)
            kids = [c for c in toks[i].children if c.dep_ == "nmod"] if self.use_parser else []
            if kids:
                effect = self._trim([t for g in self._groups(kids[0]) for t in g])
        if not cause or not effect or self._is_animate(cause):
            return []
        return [(cause, effect)]
