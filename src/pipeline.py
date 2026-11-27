import argparse
import json
from dataclasses import replace

from src.entity_resolution import Embedder, EntityResolver, normalize
from src.extractors import DEFAULT_MODEL_PATH, MODES
from src.languages import SUPPORTED, LanguageAdapter, UnsupportedLanguageError, adapter_for_text, get_adapter
from src.graph import CausalGraph
from src.inference import InferenceConfig, infer
from src.reasoning import find_chains
from src.generate import answer


RESOLVE_LEVELS = ("none", "exact", "full")


def get_language_adapter(text: str, lang: str | None = None, use_parser: bool = True) -> LanguageAdapter:
    """The adapter for ``lang`` ('en' / 'ru'), or for the language detected in ``text``.

    Raises ``UnsupportedLanguageError`` (a ValueError) for an unsupported language or script.
    Empty text falls back to English so that the usual "text must not be empty" error is raised.
    """
    if lang in (None, "auto"):
        if not text.strip():
            return get_adapter("en")
        return adapter_for_text(text, None, use_parser)
    return get_adapter(lang, use_parser)


def build_graph(text: str, mode: str = "rules", model_path=DEFAULT_MODEL_PATH,
                resolve: str = "exact", resolver: EntityResolver | None = None,
                lang: str | None = None, use_parser: bool = True) -> CausalGraph:
    """Extract relations and build the graph, merging nodes that denote the same entity.

    ``resolve``: "none" keeps every extracted phrase as its own node; "exact" merges phrases with the
    same normal form (offline, no embeddings); "full" also merges by embedding similarity and records
    uncertain pairs as MAYBE_SAME_AS links (downloads the sentence-transformers model on first use).
    A ready ``resolver`` overrides ``resolve``.

    ``lang`` ('en', 'ru' or None = detect from the text) selects the language adapter;
    ``use_parser=False`` is the Russian marker-only fallback. ``mode`` other than "rules" is
    English-only.
    """
    if resolve not in RESOLVE_LEVELS:
        raise ValueError(f"resolve must be one of {RESOLVE_LEVELS}, got {resolve!r}")
    # Denied relations ("does not cause") are kept as negated edges instead of being ignored.
    adapter = get_language_adapter(text, lang, use_parser)
    relations = adapter.extract_relations(adapter.parse(text), include_negated=True,
                                          mode=mode, model_path=model_path)
    graph = CausalGraph()
    if resolver is None and resolve != "none":
        resolver = EntityResolver(Embedder() if resolve == "full" else None)
    if resolver is None:
        for relation in relations:
            graph.add_relation(relation)
        return graph

    resolution = resolver.resolve([p for r in relations for p in (r.cause, r.effect)])
    for relation in relations:
        cause, effect = resolution.mapping[relation.cause], resolution.mapping[relation.effect]
        if cause == effect:        # both sides merged into one entity: a self-loop is an artifact
            continue
        graph.add_relation(replace(relation, cause=cause, effect=effect))
    for phrase, label in resolution.mapping.items():
        graph.add_alias(phrase, label)
        graph.add_alias(normalize(phrase), label)
    for a, b, score in resolution.uncertain:
        if a in graph.g and b in graph.g:
            graph.add_uncertain(a, b, score)
    return graph


def question_entities(question: str, lang: str | None = None, use_parser: bool = True):
    """Return the first two non-empty noun phrases from the question (language: see ``build_graph``)."""
    adapter = get_language_adapter(question, lang, use_parser)
    return adapter.noun_phrases(adapter.parse(question))[:2]


def _question_nodes(graph: CausalGraph, question: str, lang: str | None = None, use_parser: bool = True):
    """(source, target, error message): the graph nodes for the question's two entities."""
    ents = question_entities(question, lang, use_parser)
    if len(ents) < 2:
        return None, None, "Could not find two entities in the question."
    src, dst = graph.find_node(ents[0]), graph.find_node(ents[1])
    if not src or not dst:
        return None, None, "Entities from the question were not found in the graph."
    return src, dst, None


def run(text: str, question: str, mode: str = "rules", model_path=DEFAULT_MODEL_PATH,
        resolve: str = "exact", lang: str | None = None, use_parser: bool = True) -> str:
    lang = lang if lang not in (None, "auto") else get_language_adapter(text).lang
    graph = build_graph(text, mode, model_path, resolve, lang=lang, use_parser=use_parser)
    src, dst, error = _question_nodes(graph, question, lang, use_parser)
    return error or answer(find_chains(graph, src, dst))


def run_inference(text: str, question: str, mode: str = "rules", model_path=DEFAULT_MODEL_PATH,
                  resolve: str = "exact", config: InferenceConfig | None = None,
                  lang: str | None = None, use_parser: bool = True):
    """Signed, scored inference for the question's two entities: an InferenceResult, or an error string."""
    lang = lang if lang not in (None, "auto") else get_language_adapter(text).lang
    graph = build_graph(text, mode, model_path, resolve, lang=lang, use_parser=use_parser)
    src, dst, error = _question_nodes(graph, question, lang, use_parser)
    return error or infer(graph, src, dst, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract causal relations and answer a why/what-effect question.")
    parser.add_argument("--text", default="Drought leads to crop failure. Crop failure causes prices to rise.")
    parser.add_argument("--question", default="How does drought affect prices?")
    parser.add_argument("--extractor", choices=MODES, default="rules",
                        help="rules (baseline), model (BiLSTM tagger), or hybrid (rules, then model fallback)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--resolve", choices=RESOLVE_LEVELS, default="exact",
                        help="entity resolution: none, exact (normal-form match), full (+ embeddings)")
    parser.add_argument("--lang", choices=["auto", *SUPPORTED], default="auto",
                        help="text language; auto detects it from the script (Cyrillic -> ru)")
    parser.add_argument("--no-parser", action="store_true",
                        help="Russian only: marker-based extraction without syntactic parsing")
    parser.add_argument("--config", help="JSON file with max_length, hedge_weight, decay for the inference engine")
    parser.add_argument("--max-length", type=int, help="maximum edges per chain (default 4)")
    parser.add_argument("--hedge-weight", type=float, help="confidence factor of a hedged edge (default 0.6)")
    parser.add_argument("--decay", type=float, help="confidence factor per extra edge (default 0.9)")
    parser.add_argument("--json", action="store_true", help="print the inference result as JSON")
    args = parser.parse_args()
    config = InferenceConfig.load(args.config) if args.config else InferenceConfig()
    overrides = {k: v for k, v in (("max_length", args.max_length), ("hedge_weight", args.hedge_weight),
                                   ("decay", args.decay)) if v is not None}
    config = replace(config, **overrides)
    use_parser = not args.no_parser
    try:
        adapter = get_language_adapter(args.text, args.lang, use_parser)
    except UnsupportedLanguageError as exc:
        parser.error(str(exc))
    print(f"Extracted relations ({args.extractor}, language {adapter.lang}):")
    for rel in adapter.extract_relations(adapter.parse(args.text), include_negated=True,
                                         mode=args.extractor, model_path=args.model):
        flags = [f"polarity {rel.polarity:+d}" if rel.polarity else "",
                 "negated" if rel.negated else "", "hedged" if rel.hedged else ""]
        flags = ", ".join(f for f in flags if f)
        print(f"  {rel.cause} -> {rel.effect}{f' ({flags})' if flags else ''}  [{rel.sentence}]")
    print("\nAnswer:")
    print(run(args.text, args.question, args.extractor, args.model, args.resolve, adapter.lang, use_parser))
    print("\nInference:")
    outcome = run_inference(args.text, args.question, args.extractor, args.model, args.resolve, config,
                            adapter.lang, use_parser)
    if isinstance(outcome, str):
        print(outcome)
    else:
        print(json.dumps(outcome.to_dict(), indent=2, ensure_ascii=False) if args.json else outcome.format())
