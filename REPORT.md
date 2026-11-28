# Report: Text-to-Logic Causal Engine

The full, current list of every number in the project is in
[docs/metrics_passport.md](docs/metrics_passport.md) (sample, criterion, averaging, dev/held-out
status for each number). This report gives the protocol and the interpretation; for specific
figures, default to the passport rather than only this file, so the two cannot drift apart after
the next code change.

## Task and relation to NLP

The system extracts cause-and-effect relations from English and (to a limited extent) Russian
text, keeps the evidence sentences, scores the effect's polarity (does it increase or decrease),
negation ("does not cause") and hedging ("may cause"), builds a graph, searches it for chains
between the question's entities, and answers with a signed, confidence-weighted result for the
best chain. This is a relation-extraction task with a logical-inference component (polarity +
inference), using spaCy tokenization, lemmatization and dependency parsing (`en_core_web_sm` /
`ru_core_news_sm`). The graph and the inference over it are the storage and logic of the NLP
result, not a goal in themselves. The full target pipeline (`CLAUDE.md`, Goal section) is
extraction → graph → inference with polarity → Graph-RAG → NLI verification; of that, Graph-RAG
retrieval and model-based NLI are not implemented (there is only an offline lexical check,
`src/nli.py`). Kazakh is a zero-shot experiment with no data, not a supported language.

## Architecture

`preprocess.py` loads spaCy (`en_core_web_sm` or `ru_core_news_sm`); `extract.py` applies
transparent patterns to the dependency tree and causal markers (English); `src/languages/`
defines per-language adapters — `EnglishAdapter` wraps the existing modules unchanged,
`RussianAdapter` works by markers only (приводить к, вызывать, из-за, вследствие, в результате,
благодаря, поэтому, следовательно, and a guarded list of influence verbs), with
`use_parser=False` as a parser-free fallback; `src/languages/detect.py` detects the language by
script. `graph.py` stores relations, source sentences, and per-edge attributes — `polarity` (+1 /
-1 / 0), `negated`, `hedged`; a versioned JSON format (`version: 2`). `src/polarity.py` computes
polarity, negation and hedging from lexicon word lists (`src/lexicon.py`, `src/lexicons/`).
`src/entity_resolution.py` merges graph nodes that mean the same thing — exact match, then cosine
similarity of `paraphrase-multilingual-MiniLM-L12-v2` embeddings above a tuned threshold
(`data/entity_thresholds.json`, tuned in-sample on 49 pairs). `reasoning.py` finds simple paths,
skipping denied edges; `src/inference.py` combines the sign and confidence along a chain (decay
per extra edge, a discount for hedging), excludes denied edges as counter-evidence, and warns
about conflicting signs and cycles. `generate.py` renders a template answer with citations for
the best chain. `src/nli.py` is an offline lexical check of a generated claim against its
evidence (word overlap + a negation mismatch check); it is not a trained NLI model and is not yet
wired into the CLI.

Trained extractor (English only): `spans.py` tags cause and effect with BIO labels; `tagger.py`
has a BiLSTM with multi-head self-attention (PyTorch, embeddings trained from scratch, attention
can be turned off with a flag); `train_tagger.py` trains the model and selects the epoch on dev.
`extractors.py` defines three modes: `rules` (baseline), `model`/`tagger`, and `hybrid` (rules
first, the model only where the rules find nothing). A separate, experimental fourth extractor —
XLM-R with a LoRA adapter (`src/model_tagger.py`, trained on Kaggle on English data: Causal News
Corpus V2 plus SemEval-2010 Task 8 train Cause-Effect spans, see `docs/xlmr_lora.md`) — exists
alongside it, with a precision-first rules+LoRA hybrid (`src/hybrid.py`,
`eval/compare_extraction.py`). There is no Russian tagger in this project; on Russian the LoRA
model is zero-shot.

A generative language model for answers (Seq2Seq), TransE, training on MNLI/e-SNLI, Graph-RAG,
and model-based NLI verification are not implemented. Answers are still template-based.

## Data and evaluation protocol

`data/processed/gold.json` contains 30 hand-written examples with 30 annotated causal relations,
including active/passive constructions, causal markers, negation, and examples with no causal
relation. This is a local project fixture; it is not drawn from a published benchmark and does
not represent one. There is no independent annotator and no inter-annotator agreement. The rules
were developed while looking at this file, so F1=1.0 on it is not a fair estimate of
generalization.

`data/processed/gold_test.json` (90 sentences, 37.8% with no causal relation) is a second,
separately written evaluation set; the rules were not changed specifically to fit it (though its
error analysis — `results/error_analysis_baseline.md` / `error_analysis_v2.md` — did inform the
rule extension, so later numbers on it are not a fully independent estimate). Sentences were
drafted with an LLM assistant; **labels have not been verified by a second annotator — this is
still an open item**, not resolved by this pass.

`data/test/en_test.jsonl` (87 sentences) and `data/test/ru_test.jsonl` (64 sentences) are genuinely
held-out sets: the rules were never looked at or tuned against them. `en_test` is where the main
limitation shows: the rules' pair-level recall on it is 0.00-0.02, i.e. the target
(overlap recall >= 0.35 at precision >= 0.75) is not met on a genuinely held-out set. The target
is recorded for `gold_test.json`, and the rules meet it there (P 0.77, R 0.61), but that set is dev (see `docs/metrics_passport.md`).

`data/entity_pairs.jsonl` (49 pairs, LLM-drafted labels) is used only to tune the entity-merge
thresholds (`data/entity_thresholds.json`); this is an in-sample tuning with no separate held-out
set for entity resolution.

`python -m src.evaluate --extractor rules|model|hybrid` computes micro precision/recall/F1 on the
full set and on a deterministic 20% slice (seed 17). The "verbs only" ablation disables
connective handling and is compared against the full rule set.

**Training data.** The BiLSTM tagger and the synthetic MLP are trained only on the 300 template
sentences of `data/processed/synthetic.jsonl` (`scripts/make_template_data.py`). An optional LLM
generator, `scripts/generate_data.py` (the only module that calls the Anthropic API; data
generation, never inference), was designed to ask `claude-haiku-5-5` for batches of 20 sentences
(16 causal, 4 non-causal) with verbatim cause/effect/marker checks and `gold.json` texts excluded,
but its batches were not valid (see "Concrete figures at submission time" below), so no
LLM-generated data is used. The synthetic data is not a corpus of natural text, so quality on it
does not show quality on real data.

**Split.** Train/dev/test are split deterministically by a SHA-1 hash of the text: 80% train, 10%
dev, 10% synthetic test (`src/train_tagger.py`, `split_of`). Dev is used only to select the
epoch. `gold.json` is never read during training and is used only as a
test set by `evaluate`. Caveat: the synthetic sentences come from one generator and can resemble
each other, so dev is not fully independent of train.

**Training metric.** Exact-match span F1 over (sentence, C/E label, start, end) triples on dev.
Written to `models/train_metrics.json`.

## Results

Commands to reproduce: `python -m src.evaluate`, `python -m src.evaluate --semeval`,
`python -m src.evaluate --gold-test`, `python -m eval.bootstrap_ci ...`, and `python -m pytest -q`.
Full numbers and their passport are in `docs/metrics_passport.md`; this section is interpretation
only.

On `gold.json` (30 examples, the same fixture the rules were written against) the full extractor
gets P=1.00, R=1.00, F1=1.00; on the deterministic 20% slice (seed 17, 6 records) the same. This
is expected (the rules were tuned on these examples) and is not a generalization estimate. The
"verbs only" ablation, which disables connective handling (P=1.00, R=0.83, F1=0.91 on the same 30
examples), shows the contribution of the connective patterns on this same small set, not a
comparison against a trained system.

**External set: SemEval-2010 Task 8.** `scripts/load_semeval.py` loads
`SemEvalWorkshop/sem_eval_2010_task_8` via `datasets`, strips the `<e1>/<e2>` markers, and assigns
a binary label: 1 for Cause-Effect in either direction, 0 for every other relation (train 8000,
1003 positive; test 2717, 328 positive). The classifiers (MLP and BiLSTM) train on the train split
for a fixed 5 epochs, seed 17, with no epoch selection on the test set, and class weighting
(pos_weight ~= 7.0).

## Results of further evaluations

All numbers come from `python -m src.evaluate --semeval` and `python -m src.evaluate --gold-test`;
sentence level. 95% confidence intervals (percentile bootstrap over sentences, `eval/bootstrap_ci.py`;
the committed result files use 1000 resamples, seed 0) are given where computed.

| Sample | Method | P | R | F1 | Acc | 95% CI (F1) |
|---|---|---|---|---|---|---|
| SemEval test (2717) | MLP | 0.765 | 0.716 | 0.740 | 0.939 | [0.70, 0.78] |
| SemEval test (2717) | BiLSTM | 0.667 | 0.829 | 0.739 | 0.929 | [0.70, 0.77] |
| SemEval test (2717) | rules | 0.647 | 0.503 | 0.566 | 0.907 | not computed |
| gold_test (90) | rules | 0.977 | 0.750 | 0.848 | 0.833 | [0.76, 0.92] |
| gold_test (90) | MLP | 0.885 | 0.411 | 0.561 | 0.600 | not computed |
| gold_test (90) | BiLSTM | 0.826 | 0.339 | 0.481 | 0.544 | not computed |

On `gold.json` (30) rules gets F1 1.00, but these rules were developed on these same examples, so
this is not an independent estimate. Classifiers on `gold.json`: MLP F1 0.783, BiLSTM F1 0.875.

Relation level on `gold_test` exists only for rules. Strict criterion (the cause+effect pair must
match exactly): P 0.295, R 0.232, F1 0.260, 95% CI [0.14, 0.39] (bootstrap, 90 sentences — the
interval is wide precisely because of the sample size); overlap criterion (>=50% shared tokens on
each side): F1 0.68, 95% CI [0.55, 0.80]. **The main honest result, not gold_test**: on the
separate held-out set `data/test/en_test.jsonl` (87 sentences, never used while developing the
rules), pair-level recall drops to 0.00-0.02 — the stated target (recall >= 0.35 at
precision >= 0.75) is not met. On Russian `data/test/ru_test.jsonl` (64 sentences, 39 gold pairs,
held out, marker rules with the spaCy parser): strict F1 0.37 [0.21, 0.53], overlap F1 0.62
[0.46, 0.76]; the parser-free marker-only fallback scores higher on the same set (strict 0.52,
overlap 0.74, no CI computed). This is a 64-sentence set of explicit-marker sentences, so it shows
that the Russian marker rules work on such sentences, not that the system handles Russian text in
general.

The classifiers were trained on SemEval and were not tuned on `gold_test`; on SemEval BiLSTM and
MLP are nearly equal in F1, on `gold_test` both trail rules in recall. Per-class confusion matrix
(`results/confusion/*.json`): for both classifiers, the "not causal" class F1 is above 0.95 (the
class dominates the sample), and the causal-class F1 is around 0.74.

## Errors and limitations

- Only a limited set of explicit constructions is covered; implicit causality and causality that
  requires world knowledge are not inferred.
- Quality depends on the spaCy parser (English or Russian) and on the lexical rules; lemmatization
  and entity resolution can make mistakes. The clearest evidence of this is the recall collapse on
  `en_test.jsonl` (see above), a different domain from `gold_test.json`.
- The `gold.json` fixture is small, not stratified by construction type, and prone to example
  similarity; perfect numbers on it are not evidence of high real-world accuracy.
- The trained BiLSTM tagger overfits to the synthetic data: dev F1 1.00, but held-out overlap F1
  on `gold_test.json` is only 0.09-0.28 (depending on seed and on whether attention is on; slightly
  higher without attention), see `docs/metrics_passport.md` and `results/error_analysis_model.md`.
- The experimental XLM-R+LoRA tagger (trained on English CNC V2 + SemEval train spans, not
  Russian — see "Architecture") reaches strict span F1 0.527 on its own internal test split (a
  single run, seed 42), but as a pair extractor on the held-out `en_test` its overlap F1 is at most
  0.066 (`results/SUMMARY.md`). It mostly errs on span boundaries rather than missing relations outright: concrete
  examples and an error taxonomy are in `results/error_analysis_model.md`.
- Answer quality is only automatically checked by verifying that a path exists in the graph and
  that every edge has a source sentence (see the tests), plus the lexical, not semantic, check in
  `src/nli.py`. There is no full human evaluation of relevance or coherence.
- Russian support is marker-based rules only, with no trained tagger, no hybrid mode, and no
  Russian-specific answer templates. Kazakh is a zero-shot experiment, with no data and none
  created on purpose. Graph-RAG is not implemented.
- There is no causal corpus beyond CNC V2 and SemEval, no check of scientific truth for a
  relation, and no API dependency at inference time.
- Data licenses: CNC V2 is CC0-1.0 (its repository's `LICENSE`). The Hugging Face copy of
  SemEval-2010 Task 8 used here states no license, so the terms for redistributing
  `data/processed/semeval_*.jsonl` and `kaggle_data/semeval_cause_effect_train.jsonl` are unclear
  (open item).

## Implemented / not implemented

**Implemented:** spaCy NLP parsing (en/ru); extraction rules (English: a broader rule set;
Russian: markers only); a trained BiLSTM+attention tagger (PyTorch) on synthetic data; an
experimental XLM-R+LoRA tagger (CNC V2 + SemEval train, English); the rules/model/hybrid modes (English) plus
en/ru language adapters; polarity, negation and hedging on graph edges; entity resolution (exact
match plus embedding-based merging); `src/inference.py` — a signed, confidence-weighted result
over chains with counter-evidence and conflict/cycle warnings; an offline lexical NLI check
(`src/nli.py`); template answers; a CLI demo; evaluation, ablations and bootstrap confidence
intervals; training curves and confusion matrices; CPU latency/throughput benchmarks; error
analysis (rules and taggers separately, plus one reproduced error per component in
`results/ERRORS.md`); an LLM data-generation script (its output is not used, see below); 385 tests
plus 1 slow test; Colab and Kaggle notebooks.

**Not implemented:** Graph-RAG retrieval over the graph; model-based NLI verification (only a
lexical backend exists); a Seq2Seq answer generator; TransE; Kazakh support (a zero-shot
experiment only, no data); a trained tagger/hybrid mode and dedicated answer templates for
Russian; training on EventStoryLine and Causal-TimeBank (no local files); training on e-SNLI/MNLI;
MRR/Hit@K metrics for answers; BLEU/ROUGE and manual expert evaluation of answers; a second
annotator for `gold_test.json`; multiple seeds for the LoRA tagger (a single run so far, see
[docs/lora_rerun_seed.md](docs/lora_rerun_seed.md)). A detailed list for the slides is in
[docs/slides_fixes.md](docs/slides_fixes.md).

**Concrete figures at submission time.** The synthetic set `synthetic.jsonl` (300 sentences, 240
causal and 60 negative) is built from templates (`scripts/make_template_data.py`, field
`"source": "template"`). Generation via Claude did not produce valid batches: the response was
truncated by `max_tokens` (no log of that run is kept in the repository; `data/raw/cache.jsonl` is empty), so LLM-generated data was not used in training.
The template data is simpler than real text and gives inflated numbers on the synthetic test set.

**Split.** 80/10/10 by a SHA-1 hash of the text (training seed 17): train, dev (epoch selection),
synthetic test.
`gold.json` is an external test set; no training was ever done on it.

**Results** (from `python -m src.evaluate --table`, every number computed by that command):

| Method | Evaluated on | P | R | F1 | Note |
|---|---|---|---|---|---|
| relation extraction: rules | gold (30) | 1.000 | 1.000 | 1.000 | tp=30 fp=0 fn=0 |
| relation extraction: tagger | gold (30) | 0.375 | 0.200 | 0.261 | tp=6 fp=10 fn=24 |
| relation extraction: hybrid | gold (30) | 1.000 | 1.000 | 1.000 | the rules cover every example, so the model is never called |
| span tagger (BIO) | synthetic test (27) | 0.977 | 1.000 | 0.988 | exact-match span F1 |
| causal classifier (MLP) | synthetic test (27) | 0.778 | 1.000 | 0.875 | acc=0.778 |
| causal classifier (MLP) | gold (30) | 0.867 | 1.000 | 0.929 | acc=0.867; label = whether gold has a relation |

Note on gold: the rules were written against these same 30 examples, so their F1=1.000 is not an
independent estimate. The tagger mode is weak on gold: it confuses span boundaries (e.g. "prices"
and "rise" become two separate effects). Hybrid matches rules on gold because the rules cover
every example.

Trained tagger: best dev F1 0.988 at epoch 5 of 5 (CPU, about 4 seconds). Classifier: best epoch 2
of 5, dev F1 0.889.

## Next steps

The open items and blockers at submission time, with their reasons, are collected in
[docs/SUBMISSION_STATUS.md](docs/SUBMISSION_STATUS.md). Priorities, ordered by dependence on
external resources:

1. **No external resources needed (can be done now):** a second annotator for `gold_test.json`;
   human-verified question labels for Graph-RAG, otherwise it stays an unverified LLM draft;
   carrying the recall improvements made against `gold_test.json` over to the genuinely held-out
   `en_test.jsonl`, where recall is currently 0.00-0.02.
2. **Needs a GPU:** rerunning XLM-R+LoRA with a different seed (`docs/lora_rerun_seed.md`) to
   measure run-to-run variance; fine-tuning the tagger on a real causal-relation corpus (e.g.
   EventStoryLine, under its license) instead of template synthetic data — the current synthetic
   numbers should not be presented as an estimate of real-text performance.
3. **Not the author's decision alone:** NLI verification with a trained multilingual model instead
   of the lexical backend — this needs a one-time download of model weights while preparing the
   system, not at inference time.
