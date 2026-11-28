# Metrics passport

Every number reported for this project, with its sample, matching criterion, averaging, and
whether the sample is a **dev** fixture (used while developing the rules/thresholds/model
selection) or a **held-out** set the code under test never saw. This follows CLAUDE.md working
rule 4 ("never inflate metrics"). Regenerate with the commands in the "reproduce" column; all of
them are CPU-only and make no external API calls. Numbers that a command only prints (no result
file) are kept as console output in `results/cli_evaluate_output.txt`.

Bootstrap intervals: every committed `results/bootstrap_*.json` was computed with **1000**
resamples (`n_boot` in each file, seed 0). `eval/bootstrap_ci.py` now defaults to 2000, which moves
some interval ends by about 0.01; pass `--n-boot 1000` to reproduce the committed files exactly.

## Cause/effect extraction (pair-level: cause AND effect must match)

| method | sample | n | split | criterion | averaging | P | R | F1 | 95% bootstrap CI (F1) | reproduce |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | `data/processed/gold_test.json` | 90 sentences, 56 gold pairs | **dev** — error analysis on this set (`results/error_analysis_baseline.md`) informed the rule extension | strict (identical tokens) | micro | 0.30 | 0.23 | 0.26 | [0.14, 0.39] | `results/rules_v2.json`: `python -m eval.evaluate_extraction --method rules --output results/rules_v2.json`; CI: `python -m eval.bootstrap_ci --method rules --n-boot 1000` |
| rules | `data/processed/gold_test.json` | 90 sentences, 56 gold pairs | **dev** (see above) | overlap (>=0.5 shared tokens each side) | micro | 0.77 | 0.61 | 0.68 | [0.55, 0.80] | same commands, default criterion set |
| rules | `data/processed/gold_test.json` | 90 sentences | **dev** (see above) | sentence level (>= 1 pair predicted vs >= 1 gold relation) | binary, positive class | 0.98 | 0.75 | 0.85 | [0.76, 0.92] | same commands |
| rules, before the rule extension | `data/processed/gold_test.json` | 90 sentences, 56 gold pairs | **dev**; frozen snapshot kept for comparison (`results/baseline.json`) | strict / overlap | micro | 0.21 / 0.60 | 0.16 / 0.45 | 0.18 / 0.51 | not computed | not reproducible from the current rules (they changed); file only |
| rules | `data/test/en_test.jsonl` | 87 sentences, 52 gold pairs | **held-out** — never used to write or tune a rule | strict | micro | 0.00 | 0.00 | 0.00 | [0.00, 0.00] | `python -m eval.evaluate_extraction --method rules --data data/test/en_test.jsonl`, `python -m eval.bootstrap_ci --method rules --data data/test/en_test.jsonl --n-boot 1000` |
| rules | `data/test/en_test.jsonl` | 87 sentences, 52 gold pairs | **held-out** | overlap | micro | 0.20 | 0.02 | 0.04 | [0.00, 0.12] | same |
| rules (Russian adapter, spaCy parser) | `data/test/ru_test.jsonl` | 64 sentences, 39 gold pairs | **held-out** | strict | micro | 0.46 | 0.31 | 0.37 | [0.21, 0.53] | `results/ru_rules_parser.json`: `python -m eval.evaluate_extraction --method rules --data data/test/ru_test.jsonl --use-adapters --output results/ru_rules_parser.json`; CI: `python -m eval.bootstrap_ci --method rules --data data/test/ru_test.jsonl --use-adapters --n-boot 1000` |
| rules (Russian adapter, spaCy parser) | `data/test/ru_test.jsonl` | 64 sentences, 39 gold pairs | **held-out** | overlap | micro | 0.77 | 0.51 | 0.62 | [0.46, 0.76] | same |
| rules (Russian adapter, marker-only fallback, `--no-parser`) | `data/test/ru_test.jsonl` | 64 sentences, 39 gold pairs | **held-out** | strict / overlap | micro | 0.65 / 0.92 | 0.44 / 0.62 | 0.52 / 0.74 | not computed | `results/ru_rules_marker_only.json`: same command plus `--no-parser` |
| rules | `data/processed/gold.json` | 30 sentences, full set | **dev** — the rules were written while looking at this file | exact token-set match (`src/evaluate.py`, not the strict/overlap criteria above) | micro | 1.00 | 1.00 | 1.00 | not computed | `python -m src.evaluate` |
| rules | `data/processed/gold.json`, seed-17 slice | 6 sentences | **dev** | same as above | micro | 1.00 | 1.00 | 1.00 | not computed | `python -m src.evaluate` |
| hybrid (rules, then BiLSTM tagger) | `data/processed/gold.json` | 30 sentences | **dev** | exact token-set match (`src/evaluate.py`) | micro | 1.00 | 1.00 | 1.00 | not computed | `python -m src.evaluate --extractor hybrid` (the rules cover every sentence, so the tagger is never called) |
| rules, verbs-only ablation | `data/processed/gold.json` | 30 sentences | **dev** | same as above | micro | 1.00 | 0.83 | 0.91 | not computed | `python -m src.evaluate` |

**Known caveat that must be stated out loud in the defense:** the target recorded in
`results/extraction_comparison.json` is overlap recall >= 0.35 at precision >= 0.75 on `gold_test`,
and the rules meet it there (P 0.77, R 0.61). But `gold_test` is a dev set (its error analysis shaped
the rules); on the held-out `en_test`, the same criterion gives P 0.20, R 0.02 — nowhere near it. This is the honest result, not a rounding issue — see `results/error_analysis_v2.md`
for why (parser dependence, guarded patterns that intentionally under-generate).

## Sentence-level causal/non-causal classification

| method | sample | n | split | averaging | P | R | F1 | accuracy | not-causal-class F1 | reproduce |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP (trained on SemEval train) | SemEval-2010 Task 8 test | 2717 | **held-out** | binary, positive class | 0.77 | 0.72 | 0.74 | 0.94 | 0.97 | `python -m src.evaluate --semeval`, confusion matrix in `results/confusion/mlp_semeval.json` |
| BiLSTM (trained on SemEval train) | SemEval-2010 Task 8 test | 2717 | **held-out** | binary, positive class | 0.67 | 0.83 | 0.74 | 0.93 | 0.96 | same; `results/confusion/bilstm_semeval.json` |
| rules (as a sentence classifier) | SemEval-2010 Task 8 test | 2717 | **held-out** | binary, positive class | 0.65 | 0.50 | 0.57 | 0.91 | not computed | `python -m src.evaluate --semeval` (console only: `results/cli_evaluate_output.txt`) |
| MLP (on SemEval test) 95% bootstrap CI | SemEval test | 2717 | held-out | — | — | — | [0.70, 0.78] | — | — | `python -m eval.bootstrap_ci --semeval mlp_semeval --n-boot 1000`, `results/bootstrap_mlp_semeval_semeval_test.json` |
| BiLSTM (on SemEval test) 95% bootstrap CI | SemEval test | 2717 | held-out | — | — | — | [0.70, 0.77] | — | — | `python -m eval.bootstrap_ci --semeval bilstm_semeval --n-boot 1000`, `results/bootstrap_bilstm_semeval_semeval_test.json` |
| MLP (trained on SemEval train) | `data/processed/gold.json` | 30 | **held-out w.r.t. training** (gold.json is never trained on), but the same file the rules were tuned on | binary | 0.90 | 0.69 | 0.78 | 0.67 | not computed | `python -m src.evaluate --semeval` |
| BiLSTM (trained on SemEval train) | `data/processed/gold.json` | 30 | same caveat | binary | 0.96 | 0.81 | 0.88 | 0.80 | not computed | same |
| MLP (synthetic-trained) | synthetic.jsonl internal test split | 27 | **dev-ish**: held out from training by the deterministic hash split, but drawn from the same template distribution as training | binary | — | — | 0.88 (causal class) | 0.78 | 0.00 (not-causal class: all 6 negative sentences in this slice are predicted causal) | `python scripts/plot_training_curves.py`, `results/confusion/mlp_synthetic.json` |
| MLP (synthetic-trained) | synthetic.jsonl internal dev split | 25 | **dev** (epoch selection: best epoch 2 of 5) | binary | 0.80 | 1.00 | 0.89 | 0.80 | not computed | `models/classifier_metrics.json` (`synthetic_dev`) |
| MLP (synthetic-trained) | `data/processed/gold.json` | 30 | **held-out w.r.t. training**, same caveat as above | binary (label = gold has a relation) | 0.87 | 1.00 | 0.93 | 0.87 | not computed | `models/classifier_metrics.json` (`gold`), `python -m src.evaluate --table` |

The `mlp_synthetic` not-causal F1 of 0.00 is a real failure, not a sample-size artifact: the
synthetic-trained MLP (`models/classifier.pt`) labels every sentence of the 27-sentence test slice
causal (tp 21, fp 6, fn 0, tn 0), and on `gold.json` it also has recall 1.00 at precision 0.87
(`python -m src.evaluate --table`). It learned that almost everything is causal, which is what 240
causal vs 60 non-causal template sentences invite. The SemEval rows above are a different checkpoint
(`classifier_semeval.pt`, trained with class weighting) and say nothing about this one.

## Span tagger (BiLSTM, token-level BIO tags)

| run | sample | n | split | metric | value | reproduce |
|---|---|---|---|---|---|---|
| tagger, attention, seed 1/2/17 (15 epochs) | internal dev split of `synthetic.jsonl` (25 sentences, 40 spans) | 25 | **dev** (used for epoch selection) | exact-match span F1 over (sentence, C/E label, start, end) | 1.00 (all 3 seeds) | `models/tagger_attn_s*_metrics.json` |
| default tagger `models/tagger.pt` (attention, seed 17, 5 epochs) | same dev split | 25 | **dev** | same | 0.988 | `models/train_metrics.json`; `python -m src.train_tagger --epochs 5` |
| default tagger `models/tagger.pt` | `synthetic.jsonl` internal test split | 27 | **dev-ish** (held out by the hash split, same template distribution) | same | P 0.977, R 1.000, F1 0.988 | `python -m src.evaluate --table` (`results/cli_evaluate_output.txt`) |
| default tagger `models/tagger.pt`, `--extractor model` | `data/processed/gold.json` | 30 sentences | **dev** (rules fixture; never trained on) | exact token-set match of pairs (`src/evaluate.py`) | P 0.375, R 0.200, F1 0.261 | same |
| tagger, attention, seed 1 / 2 / 17 | `data/processed/gold_test.json` | 90 sentences, 56 pairs | **held-out** | pair-level strict F1 | 0.061 / 0.065 / 0.076 | `results/attention/attention_vs_noattention.json` |
| tagger, attention, seed 1 / 2 / 17 | `data/processed/gold_test.json` | 90 | **held-out** | pair-level overlap F1 | 0.091 / 0.130 / 0.127 | same |
| tagger, no attention, seed 1 / 2 / 17 | `data/processed/gold_test.json` | 90 | **held-out** | pair-level strict F1 | 0.077 / 0.081 / 0.091 | same |
| tagger, no attention, seed 1 / 2 / 17 | `data/processed/gold_test.json` | 90 | **held-out** | pair-level overlap F1 | 0.282 / 0.222 / 0.250 | same |

The dev F1 of 1.00 and the held-out overlap F1 of 0.09–0.28 (attention runs sit at the low end,
0.09–0.13; no-attention runs are higher, 0.22–0.28) on the same tagger is the single clearest
"overfits to the 240-sentence synthetic template distribution" finding in this project — it is
reported plainly here rather than only citing the dev number. That attention comes out behind
no-attention on this particular held-out set is itself worth stating in the defense rather than
hiding behind the aggregate dev F1.

## Kaggle XLM-R + LoRA tagger (English cause/effect spans, CNC V2 + SemEval-2010 train)

The training data is English: CNC V2 plus SemEval-2010 Task 8 train Cause-Effect spans
(`docs/xlmr_lora.md`); there is no Russian span-annotated training set in this project. The
adapter weights are git-ignored, so every LoRA number below and in `results/SUMMARY.md` needs the
local `models/xlmr_cause_effect_lora/adapter_model.safetensors` to reproduce.

| sample | n | split | metric | value | reproduce |
|---|---|---|---|---|---|
| internal validation split (630 sentences; 451 CNC + 160 SemEval-train documents) | 630 | **dev** (used to pick the best checkpoint) | strict seqeval span F1 (model's own selection metric) | 0.546 | `models/xlmr_cause_effect_lora/run_card.json` |
| internal test split (639 sentences from 611 documents: 467 CNC + 144 SemEval-train) | 639 sentences, 955 gold entities | **held-out w.r.t. this training run**, but neither the official hidden CNC test set nor the SemEval test set (see `docs/xlmr_lora.md`); single run, seed 42 | strict span P/R/F1 (micro) | 0.470 / 0.600 / 0.527 | `models/xlmr_cause_effect_lora/test_metrics.json` |
| same | same | same | partial-match F1 | 0.698 | same |

The same adapter as a pair extractor on `gold_test.json` / `en_test.jsonl` / `ru_test.jsonl`
(alone, and in the precision-first hybrid of `src/hybrid.py` with span threshold 0.7 chosen on the
internal validation split only) is scored in `results/extraction_comparison.json`, shown as section
1 of `results/SUMMARY.md` with the same strict/overlap criteria, micro averaging and dev/held-out
labels as the rules rows above (`python -m eval.compare_extraction`). On `ru_test` the model is
zero-shot. On the held-out `en_test` no LoRA variant exceeds overlap F1 0.066 (threshold 0.7).
`results/extraction_comparison_old_model.json` is an earlier version of this comparison (per its
file name, with an earlier model); it is not cited anywhere and is kept for history only.

## Latency / throughput (not a quality metric — hardware-dependent)

See `results/latency.json` for the exact machine/environment. Single-sentence, single-threaded CPU
inference, `data/processed/gold_test.json` sentences cycled to n=30, after one warm-up call per
method (`python scripts/benchmark_latency.py`):

| method | median latency | p95 latency | throughput |
|---|---|---|---|
| rules | 6.96 ms | 10.54 ms | 139 sentences/s |
| tagger (BiLSTM) | 9.72 ms | 33.72 ms | 71 sentences/s |
| lora (XLM-R + LoRA) | 44.74 ms | 69.72 ms | 21 sentences/s |

A rerun on the same machine during the submission audit (2026-11-28) gave 5.90 / 8.23 / 48.81 ms
medians: expect differences of 10-20% between runs. The committed file is the one reported.

## Entity resolution thresholds

| sample | n | split | metric | value | reproduce |
|---|---|---|---|---|---|
| `data/entity_pairs.jsonl` (49 hand-written pairs, LLM-drafted labels) | 49 | **in-sample** — thresholds are tuned directly on this set, there is no separate held-out set for entity resolution | merge decision F1 at the tuned `high` threshold (0.81) | 0.857 | `data/entity_thresholds.json` only — **not reproduced** by the current `scripts/tune_entity_thresholds.py`, which prints high 0.50, low 0.50, F1 0.868 on the same pairs (open item, `docs/SUBMISSION_STATUS.md`) |

## What is explicitly *not measured*

- No calibrated confidence: `src/inference.py`'s confidence (hedge discount, decay per hop) is a
  heuristic weight, not a probability fit to any data.
- No NLI accuracy number: `src/nli.py` is a lexical heuristic with no labeled evaluation set of its
  own (see CLAUDE.md "Current status").
- No Graph-RAG retrieval metric (MRR / Hit@k): out of scope for this pass — a question set would
  need human-verified gold chains before reporting a number, per CLAUDE.md working rule 4.
- No GPU latency number for the LoRA tagger: it was only benchmarked on CPU here; Kaggle training
  throughput (`train_runtime`, `train_samples_per_second`) is in
  `models/xlmr_cause_effect_lora/training_history.json` but that is training throughput, not
  inference latency.
