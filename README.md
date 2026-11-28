# Text-to-Logic Causal Engine

A bilingual (English/Russian) NLP prototype — hand-written rules plus small trained PyTorch
models — that extracts cause-and-effect statements from text, builds a directed graph of them
with polarity and negation/hedging, and answers a question with a signed, evidence-cited chain of
reasoning. Graph-RAG retrieval and model-based NLI verification of the answer are the two pieces
of the original design goal (see `CLAUDE.md`) that are **not** implemented; everything else below
is.

The system has three interchangeable extraction modes for English: `rules` (hand-written spaCy
rules, the baseline), `model` or `tagger` (a BiLSTM with our own multi-head self-attention,
trained in PyTorch to tag cause and effect spans), and `hybrid` (rules first, with the model as
fallback for sentences the rules miss). An experimental XLM-R + LoRA token tagger
(`src/model_tagger.py`, trained on Kaggle; weights not in git) is a fourth, separately benchmarked
extractor, with a precision-first rules+LoRA hybrid in `src/hybrid.py`. Russian
uses a marker-based rule adapter only (no tagger, no hybrid mode); Kazakh is a zero-shot
experiment only, with no training or evaluation data. spaCy handles linguistic parsing, NetworkX
handles graph search, `src/entity_resolution.py` merges near-duplicate node phrases by embedding
similarity, `src/polarity.py` and `src/inference.py` turn edges into a signed, confidence-weighted
answer, and `src/nli.py` is an offline lexical-overlap sanity check on the generated claim (not a
trained NLI model). Two sentence-level classifiers with learned embeddings, an MLP and a BiLSTM,
are trained on the public SemEval-2010 Task 8 data (binary: Cause-Effect or not,
`scripts/load_semeval.py`). They answer "does this sentence state a causal relation?" and do not
produce cause/effect pairs, so they do not feed the graph. No API is used at inference time; see
[docs/metrics_passport.md](docs/metrics_passport.md) for every reported number and
[CLAUDE.md](CLAUDE.md) for the full module-by-module map.

## How it works

1. spaCy (or, for Russian, `ru_core_news_sm`) splits the input into sentences and analyzes their
   words and grammatical dependencies.
2. Extraction rules look for supported causal verbs (such as *cause*, *lead*, and *result*) and
   connectives (such as *because of* and *therefore*). Each extracted relation is represented as
   `cause -> effect`, keeps its source sentence, and is scored for polarity (does the effect go up
   or down), negation ("does not cause") and hedging ("may cause").
3. The relations become directed edges in a graph; near-duplicate node phrases ("crop failure" /
   "failure of the crop") can be merged by `entity_resolution.py`. If a question mentions two graph
   entities, `src/inference.py` enumerates the chains between them and combines each chain's sign
   and confidence (denied edges are excluded and kept as counter-evidence).
4. The answer generator describes the best chain and prints the sentences that support its edges.

For example, the statements “Drought leads to crop failure” and “Crop failure causes prices to rise” form the chain `drought -> crop failure -> price rise`.

## Requirements and setup

- Python 3.10 or newer
- spaCy 3.7 or newer
- NetworkX 3.0 or newer
- PyTorch 2.0 or newer (CPU is enough)
- HuggingFace `datasets`, `transformers`, `peft` (SemEval download and the LoRA tagger)
- `sentence-transformers` (entity resolution's embedding similarity)
- The spaCy English model `en_core_web_sm`; for Russian, `ru_core_news_sm` (see `requirements.txt` for exact pins)

In PowerShell (tested with Python 3.10 on Windows, CPU only):

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
python -m pip install -r requirements.txt
python -m pytest                    # expected: 385 passed, 1 deselected
```

`requirements.txt` installs both spaCy models (`en_core_web_sm`, `ru_core_news_sm`) from their
GitHub release wheels, so `python -m spacy download en_core_web_sm` is only needed if you skip it.

What needs more than a CPU and the cloned repository:

| step | needs |
|---|---|
| `pip install -r requirements.txt` | network (PyPI, GitHub release wheels) |
| `python -m pytest -m slow`, `--resolve full`, `scripts/tune_entity_thresholds.py` | one-time download of `paraphrase-multilingual-MiniLM-L12-v2` (network) |
| `python scripts\load_semeval.py`, `scripts/download_semeval_spans.py` | network (Hugging Face `datasets`); the processed SemEval JSONL is already committed |
| `--extractor tagger`/`hybrid`, `python -m src.evaluate --table`/`--semeval`/`--gold-test`, bootstrap on classifiers | local checkpoints `models/*.pt` (git-ignored): create them with the training commands below |
| LoRA tagger (`src/model_tagger.py`, `eval/compare_extraction.py`, `lora` in `scripts/benchmark_latency.py`) | the adapter weights `models/xlmr_cause_effect_lora/adapter_model.safetensors` and `tokenizer.json` (git-ignored, from the Kaggle run) plus a one-time `xlm-roberta-base` download |
| `notebooks/train_xlmr_lora.ipynb` | a Kaggle GPU (T4/P100) |
| `python scripts\generate_data.py` (without `--dry-run`) | `ANTHROPIC_API_KEY`; never used at inference time |

The default parser is `en_core_web_sm`. To use a different installed spaCy model, set `CAUSAL_ENGINE_SPACY_MODEL` to its name.

## Run the demo

```powershell
python -m src.pipeline
```

Provide your own text and question:

```powershell
python -m src.pipeline --text "Drought leads to crop failure. Crop failure causes prices to rise." --question "How does drought affect prices?"
python -m src.pipeline --lang ru --text "Засуха привела к неурожаю." --question "Как засуха влияет на неурожай?"   # Russian, rules-only
```

The program first prints the extracted relations, then gives an answer based on the best path
`src/inference.py` finds (sign, confidence, evidence) and lists its evidence sentences. If it
cannot resolve the question entities or find a path, it reports that instead — which happens
easily in Russian if the question's wording doesn't share a token with the extracted node (node
matching is lexical, see "What the project can and cannot do" below; e.g. a question using
"урожай" will not resolve against the extracted node "неурожай").

On Windows, printing Cyrillic output to the default `cp1252` console can raise
`UnicodeEncodeError`; set `$env:PYTHONIOENCODING = "utf-8"` first, or run `chcp 65001`.

## Train the neural extractor

Training runs on CPU in a few seconds on the template data. No API key is needed.

```powershell
python scripts\make_template_data.py                                  # 300 template sentences (240 causal, 60 not)
python -m src.train_tagger --epochs 5                                 # models\tagger.pt
python -m src.classifier --epochs 5                                   # models\classifier.pt (synthetic MLP)
python -m src.evaluate --table                                        # comparison table (all numbers computed here)
python -m src.pipeline --extractor tagger --text "..." --question "..."
```

SemEval sentence classifiers (CPU, 5 epochs, seed 17; the first run downloads SemEval through `datasets`):

```powershell
python scripts\load_semeval.py                                        # data\processed\semeval_train.jsonl, semeval_test.jsonl
python -m src.classifier --semeval                                    # models\classifier_semeval.pt (MLP)
python -m src.classifier --semeval --bilstm                           # models\bilstm_semeval.pt (BiLSTM)
```

Optional LLM data (needs `ANTHROPIC_API_KEY` in your own terminal): `python scripts\generate_data.py --limit 1`. It writes `data/processed/synthetic_llm.jsonl` and does not touch the template data.

Training also runs in Google Colab: see `notebooks/train_colab.ipynb`. The XLM-R + LoRA token
tagger (`models/xlmr_cause_effect_lora/`, an experimental extractor trained on English data — the
Causal News Corpus V2 plus SemEval-2010 train Cause-Effect spans — and benchmarked separately from
the three above) is trained on Kaggle; see [docs/xlmr_lora.md](docs/xlmr_lora.md),
[kaggle_data/README.md](kaggle_data/README.md) and
[docs/lora_rerun_seed.md](docs/lora_rerun_seed.md) to run or rerun it.

Entity-resolution merge thresholds (`data/entity_thresholds.json`) are tuned with
`python scripts\tune_entity_thresholds.py --write` on `data/entity_pairs.jsonl` (in-sample, see
[docs/metrics_passport.md](docs/metrics_passport.md)).

## Evaluation fixture

`data/processed/gold.json` is a small, manually annotated project fixture. Run the local relation-extraction evaluation with:

```powershell
python -m src.evaluate
```

The evaluator reports micro-averaged precision, recall, and F1 for the full fixture, a deterministic 20% slice selected with seed 17, and a `verbs only` ablation. This fixture is for development checks, not a public benchmark. The held-out slice is small, is not stratified, and may contain examples similar to the rest; it does not establish generalization to new data. The project does not train on the fixture. See [REPORT.md](REPORT.md) for the detailed protocol, results, and limitations.

Two further evaluations, both sentence-level for the classifiers:

```powershell
python -m src.evaluate --semeval      # MLP and BiLSTM vs rules on the SemEval test set (2717) and on gold.json
python -m src.evaluate --gold-test    # rules, MLP and BiLSTM on data/processed/gold_test.json (90 sentences)
```

`data/processed/gold_test.json` is a second annotated set (90 sentences, 37.8% without a causal relation) written for this evaluation. It was not used for training, and the extraction rules were not changed to fit it (its error analysis *did* inform later rule changes — see `results/error_analysis_baseline.md` / `error_analysis_v2.md` — so later scores on it are not a fully independent estimate). Sentences were drafted with an LLM assistant; **labels have not been independently verified by a second annotator — this is still open**, not resolved by this pass. Relation-level scores are exact-match or overlap matches of cause/effect phrases (see `eval/evaluate_extraction.py`); only rules produce pairs among the built-in extractors.

Bootstrap confidence intervals for all of the above (is a reported number noise or a real effect
at this sample size?), per-class confusion matrices for the classifiers, CPU latency/throughput,
and concrete error examples (including the taggers' span-boundary errors) are in
`eval/bootstrap_ci.py`, `scripts/plot_training_curves.py`, `scripts/benchmark_latency.py`, and
`results/error_analysis_*.md` respectively — see [docs/metrics_passport.md](docs/metrics_passport.md)
for the full index with sample/criterion/split for every number.

## Results

This section shows the current highlights; **[docs/metrics_passport.md](docs/metrics_passport.md)
is the source of truth** for every number, its sample, its criterion, and whether the sample is a
dev fixture or held out. Numbers below are sentence-level unless stated, reproduced live from
`python -m src.evaluate --semeval` / `--gold-test` (console output kept in
`results/cli_evaluate_output.txt`). Confidence intervals are percentile bootstrap over sentences
with 1000 resamples (the committed `results/bootstrap_*.json`). `results/SUMMARY.md` is the
generated table of all result files (`python scripts\make_report.py`).

SemEval-2010 Task 8 test (2717 sentences, held out, Cause-Effect vs other), sentence-level:

| Method | P | R | F1 | 95% bootstrap CI (F1) |
|---|---|---|---|---|
| rules | 0.647 | 0.503 | 0.566 | not computed |
| MLP | 0.765 | 0.716 | 0.740 | [0.70, 0.78] |
| BiLSTM | 0.667 | 0.829 | 0.739 | [0.70, 0.77] |

`gold_test.json` (90 sentences; dev for the rules, held out for the classifiers), sentence-level:

| Method | P | R | F1 | 95% bootstrap CI (F1) |
|---|---|---|---|---|
| rules | 0.977 | 0.750 | 0.848 | [0.76, 0.92] |
| MLP | 0.885 | 0.411 | 0.561 | not computed |
| BiLSTM | 0.826 | 0.339 | 0.481 | not computed |

Relation level on `gold_test.json` (cause **and** effect must match, rules only, strict criterion):
P 0.295, R 0.232, F1 0.260, 95% CI [0.14, 0.39] — wide, because the sample is 90 sentences; see the
overlap criterion and the en_test/ru_test held-out numbers in the passport before treating any of
this as a stable estimate.

Notes:
- On SemEval, MLP and BiLSTM have practically equal F1 (0.740 and 0.739). MLP is more precise (0.765 vs 0.667), BiLSTM more complete (recall 0.829 vs 0.716).
- Accuracy is left out of the tables because the positive class is rare (328 of 2717 SemEval test sentences); see `results/confusion/*.json` for the full confusion matrix and not-causal-class F1.
- On `gold.json` (30 sentences) the rules get F1 = 1.0, but the rules were developed on that file, so this comparison is not fair. The classifiers get F1 0.783 (MLP) and 0.875 (BiLSTM) there.
- On the held-out `data/test/en_test.jsonl` (87 sentences, a different domain from `gold_test.json`), the rules' pair-level recall is 0.00–0.02 — well short of the project's recall >= 0.35 / precision >= 0.75 target (that target is recorded for `gold_test`, where the rules meet it at P 0.77 / R 0.61 — but `gold_test` is a dev set). This is the honest, reported result, not an oversight; see `results/error_analysis_v2.md` and the passport.
- The MLP and BiLSTM classifiers decide whether a sentence contains a causal relation. They do not identify the cause and the effect.

## What the project can and cannot do

- In the default `rules` mode it detects only a limited set of explicit causal constructions implemented in the extraction rules (English: a broader rule set; Russian: markers only). The `hybrid` mode adds the trained BiLSTM tagger as a fallback for English sentences the rules miss; there is no Russian tagger or hybrid mode.
- It does not infer unstated causes, use world knowledge, or verify that a stated relation is scientifically true. `src/nli.py` only checks lexical overlap between the generated answer and its cited evidence — it is not a semantic entailment check.
- The graph records what the input text says. A path is a chain of textual claims, not proof of real-world causation. `src/inference.py` attaches a sign and a heuristic confidence to a chain, not a calibrated probability.
- Entity matching is lexical (exact or embedding-similarity merge of node phrases); it can fail or become ambiguous when question wording differs from the text, especially across languages (e.g. Russian "урожай" vs the extracted node "неурожай" — see the demo caveat above).
- Results depend on spaCy's parser (English or Russian) and the hand-written rules; the recall shortfall on `en_test` above is the clearest evidence of this.
- The trained BiLSTM span tagger is trained only on ~240 synthetic template sentences: its dev span F1 is 0.99–1.00, but its held-out overlap F1 on `gold_test.json` is only 0.09–0.28 (see the passport) — a textbook overfit-to-synthetic-data result, reported as such.
- The experimental XLM-R + LoRA tagger is trained on English data (CNC V2 plus SemEval-2010 train spans), not Russian text; there is no Russian span-annotated training data in this project. It reaches strict span F1 0.527 on its own internal test split (639 sentences: CNC and SemEval-train documents) — a single run, not yet repeated across seeds (see `docs/lora_rerun_seed.md`), and not an evaluation on the official hidden CNC test set. As a pair extractor on the held-out `en_test` its overlap F1 is at most 0.066 (`results/SUMMARY.md`).
- The SemEval classifiers are trained on general-domain English sentences from a single dataset with entity markers removed; they tell whether a sentence is causal, not which phrases are the cause and effect.
- Answers are template-based; there is no trained answer generator, no Graph-RAG retrieval, and no Kazakh training/evaluation data (Kazakh is a zero-shot experiment only).

## Plain-language summary

The project reads English or Russian text and finds explicit cause-and-effect phrases, such as
"Drought leads to crop failure." For English, the main method is a set of spaCy rules that parse
each sentence's grammar; for Russian, similar marker-based rules ("приводить к", "из-за",
"вследствие", etc.), with no trained model. Found pairs become edges in a graph; each edge carries
a sign (does the effect go up or down), negation ("does not cause"), and a hedge flag ("may
cause"). For a question, the system searches for every chain from one concept to another — e.g.
drought → crop failure → price rise — multiplies the signs and confidences along the chain, and
shows the source sentences. If the rules find nothing, the hybrid mode (English only) falls back
to a BiLSTM tagger that extracts the cause and effect spans; it was trained on template sentences,
and its quality on real text is low (see "Results"). There is also an experimental XLM-R + LoRA
tagger, trained on English data (Causal News Corpus V2 and SemEval train spans). Two classifiers trained on SemEval data (MLP
and BiLSTM) only answer whether a sentence states a causal relation and do not feed the graph; on
SemEval they find 72-83% of causal sentences, but do not say what the cause actually is. The
`src/nli.py` module is an offline check of simple word overlap with the evidence, not a real
entailment model. Graph-RAG retrieval and Kazakh are not implemented (Kazakh is a zero-shot
experiment only, with no data). This is a learning prototype, not a system for real-world
decisions.

## Defense script

Text-to-Logic Causal Engine is a bilingual (English/Russian) NLP prototype. Its core is a set of
hand-written spaCy rules. They read the grammar of each sentence and find explicit causal
statements, such as "Drought leads to crop failure" or "Crop failure causes prices to rise",
including connectives like "because of" and "therefore", and they score each relation for
polarity (does the effect increase or decrease), negation, and hedging. Each relation becomes a
directed edge in a NetworkX graph that keeps its source sentence. For a question, the inference
engine enumerates the chains between the question's entities, combines each chain's sign and
confidence, and answers with the best chain — for example drought, then crop failure, then price
rise — citing the supporting sentences; denied relations are excluded but kept as counter-evidence.

For English sentences the rules miss, the hybrid mode falls back to a BiLSTM span tagger built in
PyTorch, with its own multi-head self-attention layer. It was trained on ~240 template-generated
sentences; its dev F1 is 1.00, but its held-out overlap F1 on an independent 90-sentence test set
is only 0.09-0.28 — a clear case of overfitting to the synthetic template distribution, reported
as such rather than hidden behind the dev number. A separate experimental extractor, an XLM-R
model fine-tuned with LoRA on English Causal News Corpus V2 and SemEval train spans, reaches
strict span F1 0.527 on its own internal test split (a single run so far), but adds almost nothing
on the held-out en_test set.

The project also includes two sentence-level classifiers, an MLP and a BiLSTM, trained on
SemEval-2010 Task 8 to decide whether a sentence states a cause-effect relation. They do not
identify which phrase is the cause and which is the effect, so they do not feed the graph.

The results are reported as measured, with bootstrap confidence intervals where the sample is
small. On the SemEval test set of 2717 sentences, the rules reach F1 0.566, the MLP 0.740 (95% CI
0.70-0.78) and the BiLSTM 0.739 (95% CI 0.70-0.77). On a 90-sentence gold_test set, the rules reach
sentence-level F1 0.848, and the neural classifiers have lower recall. On a separate, held-out
87-sentence English test set, however, the rules' relation-level recall drops to 0.00-0.02 — well
short of our own recall >= 0.35 target, and the honest result to lead with rather than the
friendlier gold_test number. The rules score F1 1.0 on the 30-sentence gold file, but they were
developed while looking at that file, so that number is not a fair test. The gold_test labels were
drafted with an LLM assistant and have not been independently verified by a second annotator —
that verification is still an open item, not something this pass claims to have resolved.

The limits are clear. The system handles only explicit constructions; Russian support is
rule/marker-based only, with no tagger, no hybrid mode, and no answer templates; Kazakh is a
zero-shot experiment with no training or evaluation data. It does not infer unstated causes, use
world knowledge, or check whether a relation is true — the lexical NLI module only checks word
overlap with the cited evidence, not semantic entailment. Graph-RAG retrieval is not implemented.
The graph records what the text says, and answers are template-based. Inference runs on CPU and
makes no API calls.

## Project structure

See [CLAUDE.md](CLAUDE.md) for the full module-by-module map (what each file does, its guards and
known gaps); this is a short orientation list.

```text
src/preprocess.py     Load spaCy (en/ru) and parse text
src/extract.py        Extract explicit cause-effect relations with rules (English)
src/extractors.py     Extraction modes: rules, model (tagger), hybrid
src/languages/        Language adapters: English (wraps the above), Russian (marker rules), script-based detection
src/graph.py           Store relations, evidence sentences, polarity/negation/hedging in a graph
src/polarity.py        Score an edge's polarity, negation and hedging from lexicon cues
src/lexicon.py, src/lexicons/  Per-language cue word lists (increase/decrease/negation/hedge)
src/entity_resolution.py  Merge near-duplicate graph node phrases (exact + embedding similarity)
src/reasoning.py       Enumerate graph paths between question entities
src/inference.py       Combine a chain's sign and confidence; counter-evidence, conflict/cycle warnings
src/generate.py        Render a template answer with evidence
src/nli.py             Offline lexical-overlap check of an answer against its cited evidence
src/spans.py           Tokenization and BIO labels for cause/effect spans
src/tagger.py          BiLSTM + multi-head attention span tagger (PyTorch)
src/train_tagger.py    Train the tagger on synthetic data (dev split by hash)
src/classifier.py      MLP and BiLSTM sentence classifiers (synthetic and SemEval training)
src/model_tagger.py    Inference wrapper for the XLM-R + LoRA tagger (models/xlmr_cause_effect_lora/)
src/hybrid.py          Precision-first combination of rule pairs and LoRA pairs
src/pipeline.py        Connect the components and provide the command-line demo
src/evaluate.py        Score extraction against gold.json; --semeval and --gold-test compare methods
eval/evaluate_extraction.py  Standalone pair/sentence-level scorer (strict/overlap criteria, per language)
eval/bootstrap_ci.py   Bootstrap confidence intervals for the P/R/F1 numbers above
eval/compare_extraction.py  Rules vs LoRA vs hybrid on gold_test / en_test / ru_test
scripts/make_template_data.py, load_semeval.py, generate_data.py  Build training data (template / SemEval / optional LLM)
scripts/tune_entity_thresholds.py  Tune entity-resolution merge thresholds
scripts/plot_training_curves.py    Training curves and confusion matrices (results/curves, results/confusion)
scripts/benchmark_latency.py       CPU latency/throughput benchmark (results/latency.json)
scripts/make_report.py             Build results/SUMMARY.md from results/*.json
scripts/plot_attention.py          Attention heatmaps (results/attention/)
scripts/prepare_kaggle_cnc.py, download_semeval_spans.py  Build kaggle_data/ (CNC V2, SemEval train spans)
scripts/review_test_data.py        Interactive accept/edit/delete review of data/test/*.jsonl
data/prepare/                      Corpus converters (CNC, SemEval, BIO for XLM-R)
notebooks/train_colab.ipynb, train_xlmr_lora.ipynb  Training on Google Colab / Kaggle (the Kaggle notebook is generated by build_kaggle_notebook.py)
kaggle_data/           Training data uploaded to Kaggle for the LoRA tagger
data/processed/, data/test/  Annotated fixtures and generated SemEval/synthetic/held-out JSONL
tests/                 Automated checks for every module above and the end-to-end pipeline
results/               Result JSON, SUMMARY.md (generated), ERRORS.md, error analyses, plots
docs/metrics_passport.md   Every reported number, its sample, criterion and dev/held-out status
docs/SUBMISSION_STATUS.md  Open items and blockers at submission time
REPORT.md              Project report, evaluation protocol, and limitations
```


