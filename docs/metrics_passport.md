# Metrics passport

Every number reported for this project, with its sample, matching criterion, averaging, and
whether the sample is a **dev** fixture (used while developing the rules/thresholds/model
selection) or a **held-out** set the code under test never saw. This follows CLAUDE.md working
rule 4 ("never inflate metrics"). Regenerate with the commands in the "reproduce" column; all of
them are CPU-only and make no external API calls.

## Cause/effect extraction (pair-level: cause AND effect must match)

| method | sample | n | split | criterion | averaging | P | R | F1 | 95% bootstrap CI (F1) | reproduce |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | `data/processed/gold_test.json` | 90 sentences, 56 gold pairs | **dev** — error analysis on this set (`results/error_analysis_baseline.md`) informed the rule extension | strict (identical tokens) | micro | 0.25 | 0.23 | 0.26 | [0.14, 0.39] | `python -m eval.evaluate_extraction --method rules`, `python -m eval.bootstrap_ci --method rules` |
| rules | `data/processed/gold_test.json` | 90 sentences, 56 gold pairs | **dev** (see above) | overlap (>=0.5 shared tokens each side) | micro | 0.67 | 0.61 | 0.68 | [0.55, 0.80] | same commands, default criterion set |
| rules | `data/test/en_test.jsonl` | 87 sentences, 52 gold pairs | **held-out** — never used to write or tune a rule | strict | micro | 0.00 | 0.00 | 0.00 | [0.00, 0.00] | `python -m eval.evaluate_extraction --method rules --data data/test/en_test.jsonl`, `python -m eval.bootstrap_ci --method rules --data data/test/en_test.jsonl` |
| rules | `data/test/en_test.jsonl` | 87 sentences, 52 gold pairs | **held-out** | overlap | micro | 0.20 | 0.02 | 0.04 | [0.00, 0.12] | same |
| rules | `data/test/ru_test.jsonl` | 64 sentences | **held-out** | strict | micro | — | — | 0.37 | [0.21, 0.53] | `python -m eval.bootstrap_ci --method rules --data data/test/ru_test.jsonl --use-adapters` |
| rules | `data/test/ru_test.jsonl` | 64 sentences | **held-out** | overlap | micro | — | — | 0.62 | [0.46, 0.76] | same |
| rules | `data/processed/gold.json` | 30 sentences, full set | **dev** — the rules were written while looking at this file | exact token-set match (`src/evaluate.py`, not the strict/overlap criteria above) | micro | 1.00 | 1.00 | 1.00 | not computed | `python -m src.evaluate` |
| rules | `data/processed/gold.json`, seed-17 slice | 6 sentences | **dev** | same as above | micro | 1.00 | 1.00 | 1.00 | not computed | `python -m src.evaluate` |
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
| rules (as a sentence classifier) | SemEval-2010 Task 8 test | 2717 | **held-out** | binary, positive class | 0.65 | 0.50 | 0.57 | 0.91 | not computed | `python -m src.evaluate --semeval` |
| MLP (on SemEval test) 95% bootstrap CI | SemEval test | 2717 | held-out | — | — | — | [0.70, 0.78] | — | — | `python -m eval.bootstrap_ci --semeval mlp_semeval` |
| BiLSTM (on SemEval test) 95% bootstrap CI | SemEval test | 2717 | held-out | — | — | — | [0.70, 0.77] | — | — | `python -m eval.bootstrap_ci --semeval bilstm_semeval` |
| MLP (trained on SemEval train) | `data/processed/gold.json` | 30 | **held-out w.r.t. training** (gold.json is never trained on), but the same file the rules were tuned on | binary | 0.90 | 0.69 | 0.78 | 0.67 | not computed | `python -m src.evaluate --semeval` |
| BiLSTM (trained on SemEval train) | `data/processed/gold.json` | 30 | same caveat | binary | 0.96 | 0.81 | 0.88 | 0.80 | not computed | same |
| MLP (synthetic-trained) | synthetic.jsonl internal test split | 27 | **dev-ish**: held out from training by the deterministic hash split, but drawn from the same template distribution as training | binary | — | — | 0.88 (causal class) | 0.78 | 0.00 (not-causal class: all 6 negative sentences in this slice are predicted causal) | `python scripts/plot_training_curves.py`, `results/confusion/mlp_synthetic.json` |

The `mlp_synthetic` not-causal F1 of 0.00 is a real failure, not a sample-size artifact: the
synthetic-trained MLP (`models/classifier.pt`) labels every sentence of the 27-sentence test slice
causal (tp 21, fp 6, fn 0, tn 0), and on `gold.json` it also has recall 1.00 at precision 0.87
(`python -m src.evaluate --table`). It learned that almost everything is causal, which is what 240
causal vs 60 non-causal template sentences invite. The SemEval rows above are a different checkpoint
(`classifier_semeval.pt`, trained with class weighting) and say nothing about this one.

## Span tagger (BiLSTM, token-level BIO tags)

| run | sample | n | split | metric | value | reproduce |
|---|---|---|---|---|---|---|
| tagger, attention, seed 1/2/17 | internal dev split of `synthetic.jsonl` (25 sentences) | 25 | **dev** (used for epoch selection) | token-level F1 | 1.00 (all 3 seeds, by the final epoch) | `models/tagger_attn_s*_metrics.json` |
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

## Kaggle XLM-R + LoRA tagger (English cause/effect spans, Causal News Corpus V2)

Despite the "_ru" in `docs/xlmr_lora_ru.md`'s filename, that only marks the *document* as written
in Russian — the training data (CNC V2) is English; there is no Russian span-annotated training
set in this project.

| sample | n | split | metric | value | reproduce |
|---|---|---|---|---|---|
| CNC V2, internal validation split | — (`best_validation_f1` in `run_card.json`) | **dev** (used to pick the best checkpoint) | token-span F1 (model's own selection metric) | 0.546 | `models/xlmr_cause_effect_lora/run_card.json` |
| CNC V2, internal test split | 639 sentences, 955 gold entities | **held-out w.r.t. this training run**, but not the official hidden CNC test set (see `docs/xlmr_lora_ru.md`) | strict span P/R/F1 | 0.470 / 0.600 / 0.527 | `models/xlmr_cause_effect_lora/test_metrics.json` |
| same | same | same | partial-match F1 | 0.698 | same |

## Latency / throughput (not a quality metric — hardware-dependent)

See `results/latency.json` for the exact machine/environment. Single-sentence, single-threaded CPU
inference, `data/processed/gold_test.json` sentences cycled to n=30, after one warm-up call per
method (`python scripts/benchmark_latency.py`):

| method | median latency | p95 latency | throughput |
|---|---|---|---|
| rules | 6.96 ms | 10.54 ms | 139 sentences/s |
| tagger (BiLSTM) | 9.72 ms | 33.72 ms | 71 sentences/s |
| lora (XLM-R + LoRA) | 44.74 ms | 69.72 ms | 21 sentences/s |

## Entity resolution thresholds

| sample | n | split | metric | value | reproduce |
|---|---|---|---|---|---|
| `data/entity_pairs.jsonl` (49 hand-written pairs, LLM-drafted labels) | 49 | **in-sample** — thresholds are tuned directly on this set, there is no separate held-out set for entity resolution | merge decision F1 at the tuned `high` threshold | 0.857 | `python scripts/tune_entity_thresholds.py --write`, `data/entity_thresholds.json` |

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
