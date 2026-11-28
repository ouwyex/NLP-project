"""Language adapters: interface, English equivalence, Russian extraction (parser and marker-only
modes), language detection and the language-aware pipeline / evaluation entry points."""
import json

import pytest

from eval.evaluate_extraction import evaluate_method, lemmatize_gold, load_records
from src.extractors import extract_relations_full
from src.languages import (SUPPORTED, LanguageAdapter, UnsupportedLanguageError, adapter_for_text,
                           detect_language, get_adapter)
from src.languages.english import EnglishAdapter
from src.languages.russian import RussianAdapter
from src.lexicon import load_lexicon
from src.pipeline import build_graph, get_language_adapter, run, run_inference

MODES = [True, False]          # use_parser: dependency parse vs marker-only fallback


@pytest.fixture(params=MODES, ids=["parser", "marker-only"])
def ru(request):
    return get_adapter("ru", use_parser=request.param)


def pairs(adapter, text, include_negated=False):
    return [(r.cause, r.effect) for r in adapter.extract_relations(adapter.parse(text), include_negated)]


# ---- interface -----------------------------------------------------------------------------
CORE = ("tokenize", "lemmatize", "parse", "causal_markers", "polarity_lexicon", "normalize")


@pytest.mark.parametrize("cls", [EnglishAdapter, RussianAdapter])
def test_adapters_implement_the_interface(cls):
    adapter = cls()
    assert isinstance(adapter, LanguageAdapter)
    assert all(callable(getattr(adapter, name)) for name in CORE)


def test_interface_cannot_be_instantiated_without_the_operations():
    with pytest.raises(TypeError):
        LanguageAdapter()


def test_english_adapter_core_operations():
    a = get_adapter("en")
    assert a.tokenize("Drought causes famine.")[:3] == ["Drought", "causes", "famine"]
    assert a.lemmatize("Droughts caused famines.") == ["drought", "cause", "famine"]
    assert a.normalize("The heavy rains") == "heavy rain"
    assert a.polarity_lexicon() is load_lexicon("en")
    assert ("because", "of") in a.causal_markers()["backward"]


@pytest.mark.parametrize("text", [
    "Drought leads to crop failure. Crop failure causes prices to rise.",
    "Rain does not cause floods, but drought causes famine.",
    "Prices rose because of the drought. As a result, exports fell.",
    "Higher taxes may reduce spending.",
])
def test_english_adapter_matches_the_existing_extractor(text):
    a = get_adapter("en")
    doc = a.parse(text)
    assert a.extract_relations(doc, include_negated=True) == extract_relations_full(doc, "rules", include_negated=True)


# ---- Russian core operations --------------------------------------------------------------
def test_russian_lemmatize_normalize_tokenize():
    a = get_adapter("ru")
    assert a.lemmatize("Засухи привели к потере урожая.") == ["засуха", "привести", "к", "потеря", "урожай"]
    assert a.normalize("К потере урожая") == "потеря урожай"      # preposition dropped, lemmas
    assert a.normalize("не приводит") == "не приводить"          # negation kept
    assert a.tokenize("Из-за засухи.")[-1] == "."


def test_russian_lexicon_and_markers():
    lex = get_adapter("ru").polarity_lexicon()
    assert lex.lang == "ru"
    assert {"рост", "повышение", "увеличение", "подорожание"} <= lex.increase
    assert {"падение", "снижение", "сокращение", "неурожай", "дефицит"} <= lex.decrease
    assert "не" in lex.negation and {"может", "возможно", "вероятно"} <= lex.hedge
    markers = get_adapter("ru").causal_markers()
    assert ("поэтому",) in markers["forward"] and ("из", "-", "за") in markers["backward"]


def test_marker_only_mode_loads_no_parser():
    assert "parser" in get_adapter("ru", True).nlp.pipe_names
    assert "parser" not in get_adapter("ru", False).nlp.pipe_names


# ---- Russian extraction: 10+ sentences, both modes -------------------------------------------
CASES = [
    ("Засуха привела к потере урожая.", [("засуха", "потеря урожай")]),
    ("Рост цен обусловлен засухой.", [("засуха", "рост цена")]),
    ("Дождь вызвал паводок.", [("дождь", "паводок")]),
    ("Цены выросли из-за засухи.", [("засуха", "цена вырасти")]),
    ("Из-за засухи цены на зерно выросли.", [("засуха", "цена зерно вырасти")]),
    ("В результате засухи цены выросли.", [("засуха", "цена вырасти")]),
    ("Благодаря дождям урожай вырос.", [("дождь", "урожай вырасти")]),
    ("Засуха является причиной неурожая.", [("засуха", "неурожай")]),
    ("Цены выросли, в результате чего спрос упал.", [("цена вырасти", "спрос упасть")]),
    ("Нехватка влаги может привести к падению урожайности, поэтому цены вырастут.",
     [("нехватка влага", "падение урожайность"), ("падение урожайность", "цена вырасти")]),
]


@pytest.mark.parametrize("text, expected", CASES)
def test_russian_sentences(ru, text, expected):
    assert pairs(ru, text) == expected


INFLUENCE_CASES = [
    ("Капельная система снизила расход воды.", [("капельный система", "расход вода")]),
    ("Жара ускорила испарение влаги.", [("жара", "испарение влага")]),
    ("Заморозок повредил цветки.", [("заморозок", "цветок")]),
    ("Расходы отразились на ценниках.", [("расход", "ценник")]),
    ("Мелководье вынудило баржи брать меньше груза.", [("мелководье", "баржа брать меньше груз")]),
]


@pytest.mark.parametrize("text, expected", INFLUENCE_CASES)
def test_russian_influence_verbs(ru, text, expected):
    got = pairs(ru, text)
    assert len(got) == 1 and got[0][0].split()[-1] == expected[0][0].split()[-1]
    assert got[0][1].split()[-1] == expected[0][1].split()[-1]


@pytest.mark.parametrize("text", [
    "Компания сократила свой штат.",         # agent acting on its own thing
    "Врач помог больному встать.",           # person subject
    "Он снизил голос.",
    "Директор повысил сотрудника.",
])
def test_russian_influence_verbs_guards(ru, text):
    assert pairs(ru, text) == []


def test_russian_influence_polarity(ru):
    (rel,) = ru.extract_relations(ru.parse("Капельная система снизила расход воды."))
    assert rel.polarity == -1


@pytest.mark.parametrize("form", ["привёл", "привела", "привели", "приводит", "приведёт"])
def test_verb_forms_of_privesti_k(ru, form):
    assert pairs(ru, f"Жара {form} к неурожаю.") == [("жара", "неурожай")]


def test_cross_sentence_poetomu_cites_both_sentences(ru):
    rels = ru.extract_relations(ru.parse("Дождей не было. Поэтому урожай упал."))
    assert len(rels) == 1 and rels[0].effect == "урожай упасть"
    assert "Дождей не было." in rels[0].sentence and "Поэтому урожай упал." in rels[0].sentence


def test_russian_polarity(ru):
    rel = lambda t: ru.extract_relations(ru.parse(t))[0]  # noqa: E731
    assert rel("Засуха приводит к росту цен.").polarity == 1
    assert rel("Засуха приводит к неурожаю.").polarity == -1
    assert rel("Дожди привели к снижению дефицита воды.").polarity == 1   # two decreases
    assert rel("Дождь вызвал паводок.").polarity == 0


def test_russian_negation_is_dropped_unless_requested(ru):
    text = "Снижение осадков не приводит к неурожаю."
    assert pairs(ru, text) == []
    (rel,) = ru.extract_relations(ru.parse(text), include_negated=True)
    assert rel.negated and not rel.hedged and rel.polarity == -1


@pytest.mark.parametrize("text", [
    "Нехватка влаги может привести к падению урожайности.",
    "Нехватка влаги, возможно, приведёт к падению урожайности.",
])
def test_russian_hedging(ru, text):
    (rel,) = ru.extract_relations(ru.parse(text))
    assert rel.hedged and not rel.negated


@pytest.mark.parametrize("text", [
    "Он вызвал врача.",                       # person subject
    "Он привёл друга к врачу.",
    "Что вызывает инфляцию?",                 # question
    "Утром выпал снег.",                      # no marker
])
def test_russian_guards_produce_no_relation(ru, text):
    assert pairs(ru, text) == []


def test_russian_only_supports_the_rules_extractor():
    a = get_adapter("ru")
    with pytest.raises(ValueError, match="rules"):
        a.extract_relations(a.parse("Дождь вызвал паводок."), mode="hybrid")


# ---- language detection ---------------------------------------------------------------------
def test_detect_language_by_script():
    assert detect_language("Drought leads to crop failure.") == "en"
    assert detect_language("Засуха приводит к неурожаю.") == "ru"
    assert detect_language("Drought, то есть засуха, вызывает неурожай") == "ru"   # Cyrillic majority
    assert SUPPORTED == ("en", "ru")


@pytest.mark.parametrize("text, fragment", [
    ("Құрғақшылық өнімнің төмендеуіне әкеледі.", "Kazakh"),
    ("干旱导致歉收。", "unsupported"),
    ("12345 ... !!!", "no letters"),
])
def test_unsupported_language_gives_a_clear_error(text, fragment):
    with pytest.raises(UnsupportedLanguageError, match=fragment) as err:
        detect_language(text)
    assert "Supported languages: en, ru" in str(err.value)
    assert isinstance(err.value, ValueError)


def test_adapter_selection():
    assert isinstance(adapter_for_text("Засуха вызывает неурожай."), RussianAdapter)
    assert isinstance(adapter_for_text("Drought causes famine."), EnglishAdapter)
    assert isinstance(adapter_for_text("Drought causes famine.", lang="ru"), RussianAdapter)   # explicit wins
    with pytest.raises(UnsupportedLanguageError, match="kk"):
        get_adapter("kk")


# ---- pipeline -------------------------------------------------------------------------------
def test_pipeline_picks_the_russian_adapter_and_answers_a_multihop_question():
    text = "Засуха приводит к неурожаю. Неурожай приводит к росту цен."
    assert get_language_adapter(text).lang == "ru"
    graph = build_graph(text)
    assert set(graph.g.nodes) == {"засуха", "неурожай", "рост цена"}
    answer = run(text, "Как засуха влияет на рост цен?")
    assert "засуха" in answer and "рост цена" in answer and "Засуха приводит к неурожаю." in answer
    result = run_inference(text, "Как засуха влияет на рост цен?")
    assert result.path == ["засуха", "неурожай", "рост цена"]
    # edges -1 and +1, but the middle node "неурожай" is itself a decrease cue: drought raises prices
    assert result.sign == "+"


def test_pipeline_marker_only_flag_and_unsupported_language():
    graph = build_graph("Засуха приводит к неурожаю.", use_parser=False)
    assert ("засуха", "неурожай") in graph.g.edges
    with pytest.raises(UnsupportedLanguageError):
        build_graph("干旱导致歉收。")


def test_pipeline_english_is_unchanged_and_non_rules_modes_are_english_only():
    graph = build_graph("Drought leads to crop failure.", lang="en")
    assert ("drought", "crop failure") in graph.g.edges
    with pytest.raises(ValueError, match="rules"):
        build_graph("Засуха приводит к неурожаю.", mode="hybrid")


# ---- evaluation entry points ---------------------------------------------------------------
def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


def test_jsonl_loader_and_gold_lemmatization(tmp_path):
    path = tmp_path / "ru.jsonl"
    write_jsonl(path, [
        {"text": "Засуха привела к потере урожая.", "lang": "ru", "cause": "Засуха", "effect": "потере урожая"},
        {"text": "Утром выпал снег.", "lang": "ru", "cause": None, "effect": None},
    ])
    records = load_records(path)
    assert records[0]["relations"] == [["Засуха", "потере урожая"]] and records[1]["relations"] == []
    assert lemmatize_gold(records)[0]["relations"] == [["засуха", "потеря урожай"]]


def test_evaluate_method_on_russian_needs_adapters_and_scores_with_them():
    records = [{"text": "Засуха привела к потере урожая.", "lang": "ru", "relations": [["Засуха", "потере урожая"]]},
               {"text": "Утром выпал снег.", "lang": "ru", "relations": []}]
    with pytest.raises(ValueError, match="English-only"):
        evaluate_method("rules", records)
    for use_parser in MODES:
        res = evaluate_method("rules", lemmatize_gold(records), use_parser=use_parser, use_adapters=True)
        assert res["pair_level"]["overall"]["strict"]["f1"] == 1.0
        assert res["sentence_level"]["overall"]["sentence"]["f1"] == 1.0
