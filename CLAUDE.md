# CLAUDE.md

Guidance for Claude Code working in this repository.

## Language

All project text is written in English: code comments, docstrings, README, REPORT, docs, commit messages, and this file. Russian is used only in conversation with the user.

## Goal

A bilingual (en/ru) Text-to-Logic Causal Engine:

causal relation extraction -> graph -> logical inference with polarity -> Graph-RAG -> NLI verification of the answer.

Kazakh is a zero-shot experiment only. No Kazakh training or evaluation data exists or should be created by treating it as a supported language.

### Current status

Implemented:
- English extraction: hand-written spaCy rules, a BiLSTM span tagger, and a hybrid mode.
- Directed graph (NetworkX) with path search and template answers that cite source sentences.
- Polarity, negation and hedging (`src/polarity.py`, `src/inference.py`): edges carry `polarity`/`negated`/`hedged`, and `infer` combines them into a signed, confidence-weighted answer across a chain (see "Known limitations" for what this does not cover, e.g. `generate.answer` still ignores negation/hedging when wording the answer).
- Sentence-level classifiers (MLP and BiLSTM) for "is this sentence causal?".
- Evaluation scripts and a report (REPORT.md).

Not implemented yet:
- Graph-RAG retrieval over the graph for answering.
- NLI verification of generated answers (a lexical-only offline backend exists for lightweight answer checks, see `src/nli.py`; no model-based NLI).
- Kazakh support (zero-shot experiment only). Russian is partly done: marker-based extraction only (see `src/languages/russian.py`), no Russian answer templates, no Russian tagger/hybrid modes.

## Project structure

### Extraction rules
- `src/preprocess.py`: loads the spaCy pipeline (`en_core_web_sm`, overridable with `CAUSAL_ENGINE_SPACY_MODEL`).
- `src/extract.py`: rule-based extraction. `verb_relations` matches dependency patterns around `CAUSE_VERBS` (cause, lead, trigger, result, contribute, drive, produce, ..., plus `give rise to`); `clause_relations` matches connectives (`because of`, `due to`, `owing to`, `as a result of`, fronted `thanks to`, `so`, `therefore`, ...); `cross_sentence_relations` links adjacent sentences joined by `As a result,` / `Consequently,` / `Therefore,`; `phrase` normalizes spans to lemma strings. New patterns must stay conservative: prefer a missed pair to a false one, and add guards (negation, person subjects, infinitive `due to`, spatial `lead to`).
- `src/extractors.py`: the three extraction modes `rules`, `model` (alias `tagger`), and `hybrid` (rules first, tagger only for sentences where rules find nothing); `hybrid` without a tagger checkpoint warns and falls back to rules, `model`/`tagger` raise `FileNotFoundError`. `extract_relations_full` returns `Relation` objects with edge attributes; `extract_triples` / `extract_pairs` (used by evaluation) return `(cause, effect, sentence)` triples / pairs and drop denied relations.

### BiLSTM span tagger
- `src/spans.py`: BIO tags `O, B-C, I-C, B-E, I-E`; regex tokenizer; `make_tags` (align verbatim spans) and `decode`.
- `src/tagger.py`: `CausalTagger` = embedding -> BiLSTM -> custom multi-head self-attention (no `nn.MultiheadAttention`) -> linear.
- Attention is optional: `CausalTagger(attention=...)`, `train_tagger --attention/--no-attention` (default on; old checkpoints without the key load with attention). `forward(..., return_attention=True)` returns (heads, t, t) weights; `scripts/plot_attention.py` saves heatmaps; `tests/test_attention.py` covers shapes, padding mask, rows summing to 1. The with/without comparison is in `results/attention/attention_vs_noattention.json`.
- `src/train_tagger.py`: training on synthetic data. Deterministic hash split 80/10/10 (`split_of`); epoch selection on dev only; never reads `gold.json`.

### MLP / BiLSTM sentence classifiers
- `src/classifier.py`: `CausalClassifier` (masked mean of learned embeddings -> MLP) and `BiLSTMClassifier`. Trained on synthetic data by default, or on SemEval with `--semeval` (and `--bilstm` for the BiLSTM variant). These output a binary causal / not-causal decision and do not produce cause/effect pairs, so they do not feed the graph.

### Graph, reasoning, answers, CLI
- `src/graph.py`: `CausalGraph` wraps a `networkx.DiGraph`. Each edge keeps all supporting source sentences and the attributes `polarity` (+1 / -1 / 0 unknown), `negated`, `hedged` and `negated_sources`; merge rules for repeated (cause, effect) are in `add_relation` (an assertion wins over a denial, `hedged` needs every source hedged, conflicting polarities become 0). `to_dict` / `from_dict` / `save` / `load` write a versioned JSON (`format: causal-graph`, `version: 2`); older files without the new fields load with defaults. `find_node` tries an exact match, then a unique token-subset match.
- `src/reasoning.py`: `find_chains` enumerates simple paths between two nodes, shortest first, with per-edge evidence. Negated edges are skipped unless `include_negated=True`.
- `src/polarity.py`: `analyze(cause_toks, effect_toks)` computes polarity (product of increase/decrease cues in the linking words and the effect phrase; cues in the cause phrase are ignored), `negated` and `hedged`. Scope rules are in the module docstring.
- `src/inference.py`: `infer(graph, source, target, config)` returns an `InferenceResult` (sign `+`/`-`/`unknown`/`conflict`/`none`, confidence, best path, per-edge evidence, all chains, counter-evidence, warnings). Chain sign is the product of edge polarities times the sign of decrease cues in each intermediate node's name (so "drought -> crop failure -> price rise" is +, not - : an edge's polarity is relative to its effect's base quantity, the next edge treats the node as named; see the module docstring; unknown if any polarity is 0); confidence is the product of edge confidences (1.0, or `hedge_weight` 0.6 if hedged) times `decay` (0.9) ** (edges - 1); chains are limited to `max_length` 4 edges. Denied edges are excluded and returned as counter-evidence; opposite known signs and cycles between source and target produce warnings. The weights are heuristic config values, not calibrated. CLI: `--max-length`, `--hedge-weight`, `--decay`, `--config`, `--json`; `pipeline.run_inference` is the API.
- `src/lexicon.py` and `src/lexicons/en.json`: the cue word lists (increase, decrease, particles, negation, hedge). To add a language, add `src/lexicons/<lang>.json` with the same keys.
- `src/generate.py`: template answer for the shortest chain, with numbered evidence sentences.
- `src/nli.py`: lexical-only, offline NLI backend (`verify`, `verify_chain`) that sanity-checks a generated claim against its cited evidence by content-word overlap plus a negation-cue mismatch check; not a trained NLI model and not wired into the CLI/pipeline yet.
- `src/entity_resolution.py`: node merging. `normalize` (lemmas, edge stop words stripped, direction/negation stop words kept; Russian is a stub adapter without lemmatization), exact merge, then cosine similarity of `paraphrase-multilingual-MiniLM-L12-v2` embeddings (disk cache in `data/raw/entity_embeddings.npz`) with complete-linkage merging above `high`, `uncertain` between `low` and `high`. Pairs whose direction cues (increase vs decrease, from the lexicon) or negation differ are never merged or marked uncertain; the guard is inactive for Russian (no lexicon). Thresholds come from `data/entity_thresholds.json`.
- `src/pipeline.py`: `build_graph(..., resolve="none"|"exact"|"full")` (default `exact`; `full` loads the embedding model) merges nodes and stores `aliases` and MAYBE_SAME_AS `uncertain` links on the graph (not part of path search; saved as optional keys of format version 2). It also keeps denied relations as negated edges, `question_entities` (first two noun chunks of the question), `run`, and the CLI.

### Language adapters
- `src/languages/`: `base.LanguageAdapter` (tokenize, lemmatize, parse, causal_markers, polarity_lexicon, normalize, plus extract_relations and noun_phrases needed by the pipeline). `EnglishAdapter` wraps the existing English modules unchanged (they stay where they are because tests import them). `RussianAdapter` uses `ru_core_news_sm` with marker rules (приводить к, вызывать, a guarded list of influence verbs (снизить, ускорить, повредить, ...; non-person subject, no own-object) and clause verbs (вынудить, помочь, ...),  обусловлен, является причиной, из-за, вследствие, в результате, благодаря, поэтому, следовательно); `use_parser=False` is the marker-only fallback (no parser/NER, punctuation sentencizer). Russian lemmas fall back to pymorphy3 when the spaCy lemmatizer leaves an oblique noun unchanged.
- `src/languages/detect.py`: `detect_language` by script (Cyrillic -> ru, Latin -> en, Kazakh/Ukrainian letters or other scripts -> `UnsupportedLanguageError`). Latin-script languages other than English are not distinguished.
- `src/lexicons/ru.json`: Russian cue lists. `pipeline` takes `lang` (default: detect) and `use_parser`; CLI `--lang`, `--no-parser`. Only the `rules` extractor exists for Russian.
- `entity_resolution.py` keeps its own Russian stub (a test pins it); it is not wired to `RussianAdapter`.

### Evaluation
- `eval/evaluate_extraction.py`: standalone scorer (also reads `.jsonl` gold such as `data/test/ru_test.jsonl`; `--use-adapters [--no-parser]` runs the Russian adapter and lemmatizes non-English gold phrases with it; results `results/ru_rules_parser.json`, `results/ru_rules_marker_only.json`). Input: predicted (cause, effect) pairs and a gold file (optional `lang` field, default `en`). Two criteria: `strict` (identical normalized tokens) and `overlap` (shared tokens / longer phrase >= 0.5 on both cause and effect; formula in the module docstring). Outputs P/R/F1 per criterion and per language, plus sentence-level scores; MLP/BiLSTM classifiers emit no pairs, so their pair-level metrics are `null`. Results go to `results/*.json` (default `results/<method>_<sample>.json`). On `gold_test.json`, `results/baseline.json` is the frozen snapshot from before the rule extension and `results/after_rule_extension.json` an intermediate one (neither is reproducible from the current rules, never overwrite them); `results/rules_v2.json` is the current rules result.
- `src/evaluate.py`: relation-level micro P/R/F1 on `gold.json` (full set, seed-17 20% slice, `verbs only` ablation); `--table`, `--semeval`, `--gold-test` for sentence-level comparisons of rules, MLP, and BiLSTM.
- `eval/compare_extraction.py`: rules vs the XLM-R+LoRA tagger vs the precision-first hybrid (`src/hybrid.py`: rule pairs kept, model pairs added only above a confidence threshold and when no rule pair overlaps) on en `gold_test`, `en_test`, `ru_test`; the threshold is tuned only on the model's validation split. Needs the local LoRA weights. Result `results/extraction_comparison.json` (`extraction_comparison_old_model.json` is an earlier version, not cited).
- `src/model_tagger.py`: inference wrapper (`ModelTagger`) for the XLM-R+LoRA adapter in `models/xlmr_cause_effect_lora/`; only metadata is in git, the weights are git-ignored. See `docs/xlmr_lora.md`.
- `results/cli_evaluate_output.txt`: console output of the `src.evaluate` commands, the trace for numbers that are only printed (rules on SemEval, `--table`).
- `eval/bootstrap_ci.py`: percentile bootstrap CI (default 2000 resamples, 95%; every committed `results/bootstrap_*.json` was made with `--n-boot 1000`, so pass that to reproduce them exactly) for the P/R/F1 numbers above, by resampling records with replacement; `--method` reuses `eval.evaluate_extraction`'s predictors on a gold file, `--semeval mlp_semeval`/`bilstm_semeval` bootstraps a sentence classifier on `data/processed/semeval_test.jsonl`. Treats records as i.i.d. draws (an approximation, see the module docstring); results in `results/bootstrap_*.json`.

### Scripts and other files
- `scripts/tune_entity_thresholds.py`: tunes `high` (max merge F1) and `low` on `data/entity_pairs.jsonl` (49 hand-written pairs, LLM-drafted labels, in-sample); `--write` stores `data/entity_thresholds.json`. Open item: the current script prints high 0.50 / low 0.50 / F1 0.868, not the committed 0.81 / 0.56 / 0.857; do not `--write` without deciding this (see `docs/SUBMISSION_STATUS.md`).
- `scripts/prepare_kaggle_cnc.py`, `scripts/download_semeval_spans.py`, `data/prepare/` (`common.py` schema, `causal_news.py`, `semeval.py`, `bio.py`; README in the folder): build the span-annotated training data in `kaggle_data/` (CNC V2 train/dev, SemEval train only) for the LoRA tagger.
- `scripts/review_test_data.py`: interactive accept/edit/delete review of `data/test/en_test.jsonl` and `ru_test.jsonl`.
- `scripts/plot_attention.py`: attention heatmaps of the BiLSTM+attention tagger (`results/attention/attention_map_*.png`).
- `scripts/make_template_data.py`: writes `data/processed/synthetic.jsonl`.
- `scripts/load_semeval.py`: downloads SemEval-2010 Task 8 via `datasets` and writes binary JSONL.
- `scripts/generate_data.py`: the only module that calls the Anthropic API (data generation, not inference). Supports `--dry-run`, `--limit`, `--budget`.
- `scripts/plot_training_curves.py`: train-loss/dev-F1 curves (PNG, `results/curves/`) for the MLP classifier, the attention span tagger, and the Kaggle XLM-R+LoRA run; binary confusion matrices and per-class (causal / not-causal) P/R/F1 (JSON, `results/confusion/`) for the SemEval MLP/BiLSTM classifiers and the synthetic-test MLP.
- `scripts/benchmark_latency.py`: single-sentence, single-threaded CPU latency/throughput (median, p95, sentences/sec) for `rules`, `tagger` (BiLSTM), and `lora` (XLM-R+LoRA via `src.model_tagger`), with hardware/environment recorded alongside; `results/latency.json`.
- `scripts/make_report.py`: builds `results/SUMMARY.md` from `results/*.json` (extraction method x sample x criterion with bootstrap CIs, attention vs no attention, classifiers with per-class F1, Graph-RAG, NLI, latency); copies numbers without recomputing, and writes "not measured" for any missing result file. Rerun it after changing a result.
- `results/ERRORS.md`: five reproduced system errors, one per component (extraction, entity matching, polarity, classifier, lexical NLI), each with input, output, expected output, cause and fix.
- `notebooks/train_colab.ipynb`: training and evaluation on Google Colab.
- `notebooks/train_xlmr_lora.ipynb`: XLM-R+LoRA training on Kaggle (GPU). It is generated by `notebooks/build_kaggle_notebook.py`; edit the builder and rerun it, never the notebook by hand.
- `explore.py`: ad-hoc exploration script at the root, not part of the package.
- `docs/slides_fixes.md`: slide corrections and future-work list.
- `docs/xlmr_lora.md`: the XLM-R+LoRA tagger: training data (CNC V2 + SemEval train spans), committed run settings, how to evaluate and run it on Kaggle.
- `docs/SUBMISSION_STATUS.md`: open items and blockers at submission time, each with its reason.
- `docs/lora_rerun_seed.md`: how to rerun `notebooks/train_xlmr_lora.ipynb` on Kaggle with a different seed (`CAUSAL_SEED` env var, now configurable) to get a second data point on run-to-run variance; needs a GPU, so it is a manual step, not something run from this repo.

### Tests
- `tests/`: 385 tests (pytest) plus 1 `slow` test deselected by default (`pytest -m slow`, loads the real embedding model). `pytest.ini` sets `pythonpath = .`, `testpaths = tests`, and registers the `slow` marker.
- Current coverage: pair-matching criteria (`test_evaluate_extraction.py`), every extraction pattern with a positive and a negative example (`test_extract_rules.py`), edge attributes, lexicon, graph merge rules and serialization (`test_edge_attributes.py`), spans, tagger, classifier, extractors, SemEval loading, data generation script, the lexical NLI backend (`test_nli.py`), bootstrap CI (`test_bootstrap_ci.py`), the per-class confusion-matrix math (`test_plot_training_curves.py`), the latency benchmark helpers (`test_benchmark_latency.py`), the report builder (`test_make_report.py`), the RAG question schema (`test_rag_questions.py`), end-to-end scenarios text -> answer -> lexical NLI check for en/ru, unsupported language, empty text, uncertain entities, no path, denial, missing tagger checkpoint (`test_end_to_end.py`), and the pipeline (end-to-end sentence patterns and multi-hop answers).
- Gaps: no dedicated test file for `graph.py` (covered by `test_edge_attributes.py`), `reasoning.py` and `generate.py` (covered only through pipeline/end-to-end tests), `scripts/load_semeval.py` (only `strip_markers`), `scripts/make_template_data.py`, `src/model_tagger.py` beyond its helpers (no weights in CI), `scripts/review_test_data.py`.
- A clean checkout without `models/*.pt` passes the same suite (verified 2026-11-28).

## Data

All paths are relative to the repository root.

- `data/processed/gold.json`: 30 hand-written sentences with `(cause, effect)` relation pairs. Development fixture for rule evaluation. The rules were developed while looking at this file, so scores on it are not a fair estimate of generalization. Never used for training.
- `data/processed/gold_test.json`: 90 sentences, 37.8% without a causal relation. Written for evaluation, labels drafted with an LLM assistant and not independently verified by a second annotator. Never used for training. Its error analysis (`results/error_analysis_baseline.md`, `results/error_analysis_v2.md`) informed the rule extension, so scores on it after that change are no longer an independent held-out estimate; compare `results/baseline.json` with `results/after_rule_extension.json` with that in mind. `results/error_analysis_model.md` covers the LoRA/BiLSTM taggers' span-boundary errors on their own held-out predictions instead.
- `data/processed/synthetic.jsonl`: 300 template sentences (240 causal, 60 non-causal). Training data for the tagger and the synthetic classifier. Fields: `text`, `cause`, `effect`, `trigger`, `source`.
- `data/processed/semeval_train.jsonl` (8000 rows) and `semeval_test.jsonl` (2717 rows): binary SemEval-2010 Task 8 (Cause-Effect vs other), with entity markers removed.
- `data/test/en_test.jsonl` (87 sentences, 52 gold pairs) and `data/test/ru_test.jsonl` (64 sentences, 39 gold pairs): held-out sets, never used to write or tune a rule. Fields `text`, `lang`, `doc_id`, `cause`, `effect`, `polarity`, `negated`, `hedged`, `verified`.
- `data/entity_pairs.jsonl` and `data/entity_thresholds.json`: entity-resolution tuning pairs (49, LLM-drafted labels) and the thresholds in use.
- `kaggle_data/`: LoRA training data (CNC V2 relations and negatives, SemEval train spans); README in the folder. CNC V2 is CC0-1.0; the SemEval copy states no license (open item).
- `data/test/rag_questions.jsonl`: 36 LLM-drafted Graph-RAG questions (25 en, 11 ru; 15/12/4 one/two/three-hop, 5 without an answer) with gold chains built from the en_test/ru_test gold annotations and text, not from the system's graph. Every row is `"verified": false`; report no number on it until a person checks it. Card: `docs/rag_questions.md`.
- `data/raw/cache.jsonl`: cache of LLM generation calls (git-ignored).
- `models/`: checkpoints (`*.pt`, git-ignored) and their `*_metrics.json` files.
- `docs/metrics_passport.md`: every reported number in the project, with its sample (name, size, split), matching criterion, averaging, dev-vs-held-out status, and the command to reproduce it (CLAUDE.md working rule 4). Check this before quoting a number elsewhere, and add a row here for any new one.
- `REPORT.md` and `README.md`: report, protocol, and limitations.

## Commands

Setup (PowerShell; `requirements.txt` already installs both spaCy models from their release wheels):

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Tests (run the full suite after every change):

```powershell
python -m pytest
```

Expected result: `385 passed, 1 deselected`.

CLI:

```powershell
python -m src.pipeline --text "Drought leads to crop failure. Crop failure causes prices to rise." --question "How does drought affect prices?"
python -m src.pipeline --extractor tagger --model models\tagger.pt --text "..." --question "..."
python -m src.pipeline --extractor hybrid --text "..." --question "..."
```

Training:

```powershell
python scripts\make_template_data.py
python -m src.train_tagger --epochs 5                    # models\tagger.pt
python -m src.classifier --epochs 5                      # models\classifier.pt
python -m src.classifier --semeval                       # models\classifier_semeval.pt
python -m src.classifier --semeval --bilstm              # models\bilstm_semeval.pt
python scripts\load_semeval.py                           # SemEval JSONL (first run downloads data)
```

Evaluation:

```powershell
python -m src.evaluate                                   # relation-level, gold.json
python -m src.evaluate --extractor hybrid
python -m src.evaluate --table
python -m src.evaluate --semeval
python -m src.evaluate --gold-test
python -m eval.evaluate_extraction --method all --data data/processed/gold_test.json   # results/all_gold_test.json; never write to results/baseline.json (frozen snapshot)
python -m eval.evaluate_extraction --method rules --output results/rules_v2.json   # current rules on gold_test
python -m eval.bootstrap_ci --method rules --data data/processed/gold_test.json --n-boot 1000   # results/bootstrap_rules_gold_test.json
python -m eval.bootstrap_ci --semeval mlp_semeval --n-boot 1000                                  # bootstrap CI on SemEval test
python scripts\make_report.py                                                                     # regenerate results/SUMMARY.md
```

LLM data generation (optional, needs `ANTHROPIC_API_KEY` in the local terminal):

```powershell
python scripts\generate_data.py --dry-run
python scripts\generate_data.py --limit 1
```

## Working rules

1. Do not rewrite from scratch. Extend the existing code and keep the current modules and interfaces working.
2. After every change, run the full test suite (`python -m pytest`). The suite must keep passing in full (see "Tests" above for the current count) and none may break. Report the actual result, including failures.
3. Cover every new module with tests in `tests/`.
4. Never inflate metrics. Every reported number must state:
   - the sample (name, size, and split, e.g. "SemEval test, 2717 sentences" or "gold.json, 6-sentence seed-17 slice");
   - the matching criterion (e.g. sentence-level binary label, or exact string match of cause/effect phrases; micro vs macro averaging).
   If a set was used during development, say so next to the number.
5. Do not train on `gold.json` or `gold_test.json`. Do not change extraction rules to fit them without saying so.
6. No external API calls at inference time.
7. Project text is in English (see Language).

## Known limitations (keep in mind when changing code)

- Negation: denied relations ("does not cause", "no evidence that X causes Y") are stored as `negated` edges and skipped by path search, but `generate.answer` does not mention them; evaluation (`extract_pairs`) drops them.
- Modality: `may`, `might`, `could`, `possibly`, `likely`, `tend`, `seem`, `appear` set `hedged`; `can` is deliberately not a hedge. `generate.answer` still states hedged edges as certain ("directly causes").
- Polarity: it is the sign of the effect's direction of change ("causes crop failure" is -1, "reduces crop failure" is +1); it is only as good as the lexicon and the parse. Verbs `reduce`, `increase`, `decrease`, `boost` are extracted only with a non-agentive subject and a direct object; other influence verbs (`raise`, `improve`, `cut`, `prevent`) are not extracted.
- Parser dependence: the small spaCy model often tags present-tense "results" or a gerund subject as a noun ("Overfishing results in ..."); only part of these is recovered by `nominal_result_relations`, the rest is missed.
- `contribute`, `drive` and `thanks to` are accepted only under guards (no person subject, `drive` needs `up`/`down`, `thanks to` only sentence-initial with a comma), so many true uses are skipped on purpose.
- Cross-sentence links use the effect of the previous sentence's relation as the cause when there is one, otherwise the whole previous clause; this is an assumption about what "As a result" refers to.
- Graph nodes are lexical lemma strings: no coreference, no synonyms, "crop failure" and "failure" are different nodes.
- Question entities are the first two noun chunks, so the order of the question determines the path direction.
- `hybrid` mode pairs every predicted cause span with every predicted effect span in a sentence, which can create false edges.
- The tagger is trained on about 240 synthetic causal sentences; its quality on real text is unknown.
- The "MLP" classifier averages word embeddings and ignores word order.
- The `phrase` function contains a hand-coded `taxes` -> `tax` correction for a spaCy lemmatization error.
