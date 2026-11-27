"""Rule-based extraction of explicit causal relations from English text."""

from dataclasses import dataclass

from src.lexicon import load_lexicon
from src.polarity import analyze

CAUSE_VERBS = {"cause", "lead", "trigger", "produce", "bring",
               "result", "contribute", "drive",
               "reduce", "increase", "decrease", "boost"}
SKIP_DEPS = {"det", "aux", "auxpass", "case", "punct", "cc"}

# Conservative additions. "contribute" and "drive" are polysemous ("contribute to a charity",
# "drive a car"), so they are accepted only as real verbs and under extra guards below.
# "reduce", "increase", "decrease" and "boost" are influence verbs whose direction is read by the
# polarity analysis ("Vaccines reduce infections" is -1). They are accepted only with a direct object
# and a non-agentive subject: "The company reduced its staff" is an action, not a causal relation.
INFLUENCE_VERBS = {"reduce", "increase", "decrease", "boost"}
VERB_ONLY = {"contribute", "drive"} | INFLUENCE_VERBS   # never accepted through the nominal-predicate branch
ANIMATE_GUARDED = {"contribute"} | INFLUENCE_VERBS      # skip when the subject is a person or organization
DRIVE_PARTICLES = {"up", "down"}         # "drive up prices" is causal; "drive a car" is not
DEFAULT_PREPS = ("to",)  # "in" is locative/temporal for most verbs: "causes pollution in rivers"
PREPS_BY_VERB = {"result": ("in", "to"),  # "results in" is the causal use of "in"
                 "contribute": ("to",),  # "contribute in a debate" is not causal
                 **{verb: () for verb in INFLUENCE_VERBS}}  # only the direct object is the effect

BACKWARD = [("as", "a", "result", "of"), ("as", "a", "consequence", "of"),
            ("because", "of"), ("due", "to"), ("owing", "to"), ("thanks", "to"),
            ("because",)]
FORWARD = [("so",), ("therefore",), ("thus",), ("hence",)]
# "is due to arrive" (scheduled) is not causal: skip these markers before a bare infinitive.
INFINITIVE_GUARDED = {("due", "to"), ("owing", "to"), ("thanks", "to")}
# "thanks to" is only trusted at the start of a sentence ("Thanks to X, Y."); in the middle it is
# too often an expression of gratitude.
FRONTED_ONLY = {("thanks", "to")}

# Sentence-initial connectives whose cause is the previous sentence ("As a result, ...").
CROSS_MARKERS = [("as", "a", "result"), ("as", "a", "consequence"),
                 ("consequently",), ("therefore",)]
# "Heavy smoking results in lung cancer": the small spaCy model often tags present-tense "results"
# as a noun and the whole clause as a noun phrase. These nouns commonly form real noun compounds
# ("test results in Table 2"), so they block the recovery below.
RESULT_COMPOUNDS = {"test", "survey", "search", "election", "exam", "research", "study", "lab",
                    "poll", "trial", "game", "match", "experimental", "final", "preliminary"}
LOCATION_PREPOSITION_OBJECTS = {"table", "figure", "fig", "section", "chapter", "appendix", "panel"}
FIRST_SECOND_PERSON = {"i", "we", "you", "me", "us"}
DISCOURSE_ROOTS = {"conclude", "note", "suggest", "recommend", "propose", "argue", "expect",
                   "assume", "hope", "believe", "think", "say"}
DISCOURSE_ADJECTIVES = {"important", "necessary", "essential", "clear", "evident", "obvious",
                        "worth", "crucial", "possible", "likely"}

@dataclass
class Relation:
    cause: str
    effect: str
    sentence: str
    # Edge attributes (see src/polarity.py); the defaults keep Relation(cause, effect, sentence) valid.
    polarity: int = 0        # +1 strengthens / raises the effect, -1 weakens / lowers it, 0 unknown
    negated: bool = False    # the text denies the relation ("does not cause")
    hedged: bool = False     # the text qualifies it ("may cause", "is likely to cause")

def phrase(tokens) -> str:

    uniq = {t.i: t for t in tokens}
    toks = [uniq[i] for i in sorted(uniq)]
    # spaCy's small English model mis-lemmatizes the plural "taxes" as
    # "taxis". Keep this small, transparent correction at the normalization
    # boundary so graph nodes and gold annotations use the same surface form.
    return " ".join(("tax" if t.lower_ == "taxes" else t.lemma_.lower()) for t in toks
                    if t.dep_ not in SKIP_DEPS and not t.is_punct)

def np_tokens(head):

    excluded = set()
    for c in head.children:
        if c.dep_ in ("conj", "cc", "relcl"):
            excluded.update(t.i for t in c.subtree)
    return [t for t in head.subtree if t.i not in excluded]

def expand(head):

    return [np_tokens(h) for h in (head, *head.conjuncts)]

def is_cause_predicate(tok) -> bool:

    if tok.lemma_ not in CAUSE_VERBS:
        return False
    if tok.lemma_ in VERB_ONLY:
        return tok.pos_ == "VERB"
    if tok.pos_ == "VERB":
        return True
    return (tok.pos_ == "NOUN" and
            ((tok.dep_ == "ROOT" and any(c.dep_ in ("nsubj", "nsubjpass")
                                           for c in tok.children))
             or tok.lemma_ == "cause" and tok.dep_ == "conj"
             and tok.head.head.dep_ == "ROOT"))

def is_animate(tok) -> bool:
    """True for personal pronouns and agentive entities (he, they, 'Maria', 'Google', ...)."""
    if tok.tag_ in ("WDT", "WP"):
        return False
    return tok.pos_ == "PRON" or tok.ent_type_ in ("PERSON", "ORG", "GPE", "NORP")


def raised_subject(tok):
    """Subject of a hedging raising predicate: 'X is likely to / tends to / seems to <verb>'.

    Only heads listed as hedges in the lexicon qualify, so object control ("The law forced the
    company to reduce emissions") never lends its subject to the infinitive.
    """
    head = tok.head
    if head.i == tok.i or head.lemma_.lower() not in load_lexicon("en").hedge:
        return []
    candidates = [head]
    if head.head.i != head.i and head.head.lemma_ == "be":  # "is likely": subject sits on the copula
        candidates.append(head.head)
    for cand in candidates:
        subj = [c for c in cand.children if c.dep_ == "nsubj"]
        if subj:
            return subj
    return []


def is_place(tok) -> bool:
    """Proper nouns and location entities (Rome, Berlin): not an effect of 'lead to'."""
    return tok.pos_ == "PROPN" or tok.ent_type_ in ("GPE", "LOC", "FAC")


def nominal_result_relations(tok):
    """Recover "X results in Y" when the parser tags 'results' as the root noun.

    Fires only for a verbless sentence whose root is the noun "results" with an "in" phrase and a
    non-empty subject noun phrase on its left (not a bare "This"/"It"), and never for known noun
    compounds ("test results in Table 2") or "in Table/Figure N" objects.
    """
    if not (tok.lemma_ == "result" and tok.tag_ == "NNS" and tok.pos_ == "NOUN"
            and tok.dep_ == "ROOT"):
        return []
    if any(t.pos_ in ("VERB", "AUX") for t in tok.sent):
        return []
    left = [c for c in tok.lefts if c.dep_ not in ("advmod", "punct")]
    if any(c.dep_ == "neg" for c in tok.children) or not left:
        return []
    if tok.i > 0 and tok.doc[tok.i - 1].lemma_ in RESULT_COMPOUNDS:
        return []
    preps = [c for c in tok.children if c.dep_ == "prep" and c.lower_ == "in"]
    if len(preps) != 1:
        return []
    pobjs = [p for p in preps[0].children if p.dep_ == "pobj"]
    if not pobjs or any(is_place(p) or p.lemma_ in LOCATION_PREPOSITION_OBJECTS
                        or any(c.dep_ == "nummod" for c in p.children) for p in pobjs):
        return []
    cause_toks = [t for c in left for t in c.subtree]
    # The cause needs a real noun ("Our results in ..." has only a possessive).
    if not any(t.pos_ in ("NOUN", "PROPN") and t.dep_ != "poss" for t in cause_toks):
        return []
    if not phrase(cause_toks):
        return []
    causes = [cause_toks]
    effects = [eg for p in pobjs for eg in expand(p)]
    return [(cg, eg) for cg in causes for eg in effects]


def is_give_rise(tok) -> bool:
    """'give rise to': verb 'give' with the direct object 'rise'."""
    return (tok.lemma_ == "give" and tok.pos_ == "VERB"
            and any(c.dep_ == "dobj" and c.lower_ == "rise" for c in tok.children))


def give_rise_relations(tok, include_negated: bool = False):
    """'X gives rise to Y' -> (X, Y). Subject-less uses yield nothing; negated ones only on request."""
    children = list(tok.children)
    if not include_negated and any(c.dep_ == "neg" for c in children):
        return []
    subj = [c for c in children if c.dep_ == "nsubj" and c.tag_ not in ("WDT", "WP")]
    if not subj:
        return []
    rise = next(c for c in children if c.dep_ == "dobj" and c.lower_ == "rise")
    preps = [c for c in (*rise.children, *children)
             if c.dep_ in ("prep", "dative") and c.lower_ == "to"]
    effects = []
    for prep in preps:
        for p in prep.children:
            if p.dep_ == "pobj":
                effects += expand(p)
    return [(cg, eg) for cg in expand(subj[0]) for eg in effects]


def verb_relations(sent, include_negated: bool = False):

    pairs = []
    for tok in sent:
        if is_give_rise(tok):
            pairs.extend(give_rise_relations(tok, include_negated))
            continue
        nominal = nominal_result_relations(tok)
        if nominal:
            pairs.extend(nominal)
            continue
        if not is_cause_predicate(tok):
            continue
        children = list(tok.children)

        if not include_negated and any(c.dep_ == "neg" for c in children):
            continue

        if tok.lemma_ == "drive" and not any(
                c.dep_ == "prt" and c.lower_ in DRIVE_PARTICLES for c in children):
            continue

        subj = [c for c in children if c.dep_ == "nsubj"]
        subjpass = [c for c in children if c.dep_ == "nsubjpass"]
        if not subj and not subjpass and tok.dep_ == "xcomp":
            subj = raised_subject(tok)

        if tok.lemma_ in ANIMATE_GUARDED and subj and is_animate(subj[0]):
            continue

        # The small spaCy model occasionally parses coordinated nominal
        # predicates ("Drought and war cause famine") as a noun compound
        # instead of a verb. Recover that common pattern from the dependency
        # tree: the effect is the predicate's root/head and cause phrases are
        # its nominal modifiers and compounds.
        if tok.pos_ == "NOUN" and not subj and not subjpass:
            effect_head = tok.head
            while effect_head.head != effect_head and effect_head.dep_ != "ROOT":
                effect_head = effect_head.head
            if effect_head.dep_ == "ROOT" and effect_head != tok:
                cause_heads = [c for c in children if c.dep_ in ("nmod", "compound", "conj")]
                # Some parser versions attach a coordinated cause to the
                # predicate while attaching the first cause to the effect.
                cause_heads.extend(c for c in effect_head.children
                                   if c.dep_ in ("nmod", "nsubj", "compound")
                                   and c not in cause_heads)
                cause_heads.extend(c for c in tok.children
                                   if c.dep_ in ("nmod", "compound", "conj")
                                   and c not in cause_heads)
                causes = []
                for head in cause_heads:
                    causes.extend([t for t in group if t != tok]
                                  for group in expand(head))
                effects = [[effect_head]]
                for cg in causes:
                    for eg in effects:
                        pairs.append((cg, eg))
                continue

        if subj and subj[0].tag_ in ("WDT", "WP") and tok.dep_ != "relcl":
            continue  # "what causes inflation", "who triggers the alarm": questions, not relations

        if subj:
            subj_tok = subj[0]
            if subj_tok.tag_ in ("WDT", "WP") and tok.dep_ == "relcl":

                causes = expand(tok.head)
            else:
                causes = expand(subj_tok)

            effects, from_causes = [], []
            for c in children:
                if c.dep_ == "dobj":
                    # "The company reduced its staff": an agent acting on its own thing
                    if tok.lemma_ in INFLUENCE_VERBS and any(
                            g.dep_ == "poss" and g.pos_ in ("PRON", "DET") for g in c.children):
                        continue
                    effects += expand(c)
                elif c.dep_ in ("xcomp", "ccomp"):
                    effects.append(list(c.subtree))
                elif c.dep_ == "prep":
                    pobjs = [p for p in c.children if p.dep_ == "pobj"]
                    if c.lower_ in PREPS_BY_VERB.get(tok.lemma_, DEFAULT_PREPS):
                        for p in pobjs:
                            if tok.lemma_ == "lead" and is_place(p):
                                continue  # spatial use: "The road leads to Rome."
                            effects += expand(p)
                    elif c.lower_ == "from" and tok.lemma_ == "result":
                        for p in pobjs:
                            from_causes += expand(p)
            for cg in causes:
                for eg in effects:
                    pairs.append((cg, eg))

            for cg in from_causes:
                for eg in causes:
                    pairs.append((cg, eg))

        elif subjpass:
            effects = expand(subjpass[0])
            causes = []
            for c in children:
                if c.dep_ == "agent":
                    for p in c.children:
                        if p.dep_ == "pobj":
                            causes += expand(p)
            for cg in causes:
                for eg in effects:
                    pairs.append((cg, eg))
    return pairs

def match_marker(words, i, markers):
    for m in markers:
        if tuple(words[i:i + len(m)]) == m:
            return len(m)
    return 0

def clause_relations(sent):

    toks = list(sent)
    words = [t.lower_ for t in toks]
    for i in range(len(toks)):
        n = match_marker(words, i, BACKWARD)
        if n:
            marker = tuple(words[i:i + n])
            if marker in FRONTED_ONLY and i != 0:
                continue
            if (marker in INFINITIVE_GUARDED and i + n < len(toks)
                    and toks[i + n].tag_ == "VB"):
                continue
            rest = toks[i + n:]
            if i == 0:
                comma = next((k for k, t in enumerate(rest) if t.text == ","), None)
                if comma is None:
                    return []
                return [(rest[:comma], rest[comma + 1:])]
            return [(rest, toks[:i])]
        n = match_marker(words, i, FORWARD)
        if n and i > 0:
            return [(toks[:i], toks[i + n:])]
    return []

def _is_assertion(sent) -> bool:
    """A declarative clause: not a question, a verbal root, and an explicit subject."""
    if sent.text.strip().endswith("?"):
        return False
    root = sent.root
    if root.pos_ not in ("VERB", "AUX"):
        return False
    return any(c.dep_ in ("nsubj", "nsubjpass") for c in root.children)


def cross_sentence_relations(prev, sent):
    """Link two adjacent sentences joined by a sentence-initial connective.

    Handles "As a result,", "As a consequence,", "Consequently," and "Therefore," followed by a
    comma. The effect is the rest of ``sent``. The cause is taken from ``prev``: if ``prev`` itself
    states a relation, its effect (the proximate cause, so chains continue); otherwise the whole
    previous clause. Conservative: both sentences must be declarative with a verbal root, the effect
    must not have a first/second-person subject ("Therefore, we conclude ...") nor a discourse verb
    or adjective ("it is important to note ..."), and the connective must be followed by a comma.
    """
    if prev is None:
        return []
    toks = list(sent)
    lead = 0
    while lead < len(toks) and toks[lead].is_punct:
        lead += 1
    words = [t.lower_ for t in toks]
    n = match_marker(words, lead, CROSS_MARKERS)
    comma = lead + n
    if not n or comma >= len(toks) or toks[comma].text != ",":
        return []
    effect_toks = toks[comma + 1:]
    if len(effect_toks) < 2 or not _is_assertion(sent) or not _is_assertion(prev):
        return []
    subject = next(c for c in sent.root.children if c.dep_ in ("nsubj", "nsubjpass"))
    if subject.lower_ in FIRST_SECOND_PERSON or sent.root.lemma_ in DISCOURSE_ROOTS:
        return []
    if any(c.dep_ in ("acomp", "attr") and c.lemma_ in DISCOURSE_ADJECTIVES
           for c in sent.root.children):
        return []
    causes, seen = [], set()
    for _, effect in verb_relations(prev) + clause_relations(prev):
        key = phrase(effect)
        if key and key not in seen:
            seen.add(key)
            causes.append(effect)
    if not causes:
        causes = [[t for t in prev if not t.is_punct]]
    return [(cause, effect_toks) for cause in causes]


def extract_relations(doc, include_negated: bool = False) -> list[Relation]:
    """Extract relations with their edge attributes.

    Relations that the text denies ("does not cause", "no evidence that X causes Y") are dropped
    unless ``include_negated`` is set; then they are returned with ``negated=True``.
    """
    relations, seen = [], set()
    prev = None
    for sent in doc.sents:
        sentence = sent.text.strip()
        candidates = [(c, e, sentence)
                      for c, e in verb_relations(sent, include_negated) + clause_relations(sent)]
        if prev is not None:
            evidence = f"{prev.text.strip()} {sentence}"
            candidates += [(c, e, evidence) for c, e in cross_sentence_relations(prev, sent)]
        prev = sent
        for cause_toks, effect_toks, evidence in candidates:
            cause, effect = phrase(cause_toks), phrase(effect_toks)
            if not cause or not effect or cause == effect:
                continue
            if (cause, effect) in seen:
                continue
            attrs = analyze(cause_toks, effect_toks)
            if attrs.negated and not include_negated:
                continue
            seen.add((cause, effect))
            relations.append(Relation(cause, effect, evidence,
                                      attrs.polarity, attrs.negated, attrs.hedged))
    return relations
