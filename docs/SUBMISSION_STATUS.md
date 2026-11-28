# Submission status

State after the submission audit of 2026-11-28. Every item is **open**. Blockers need a person, a
GPU, or a decision only the author can make; they were not worked around. Numbers are quoted from
`docs/metrics_passport.md`.

## Verified in the audit

- `python -m pytest`: 385 passed, 1 deselected. `python -m pytest -m slow`: 1 passed. A clean
  checkout without the git-ignored checkpoints (`models/*.pt`) passes the same 385 tests.
- The CPU commands in README.md, REPORT.md and CLAUDE.md were run from a clean checkout with the
  local checkpoints copied in: the five pipeline demos, `src.evaluate` (all modes),
  `eval.evaluate_extraction`, `eval.bootstrap_ci`, `make_template_data`, `train_tagger`,
  `classifier` (all three), `generate_data --dry-run`, `tune_entity_thresholds`, `make_report`,
  `plot_training_curves`, `benchmark_latency`, `build_kaggle_notebook`. All exit 0, and every
  committed metric they produce is reproduced exactly (template data, retrained tagger and classifier
  numbers, evaluation outputs, bootstrap files with `--n-boot 1000`). The exceptions are entity
  thresholds (B5) and latency (below). Not run: `load_semeval.py` / `download_semeval_spans.py`
  (network), `generate_data.py --limit 1` (API key), `eval.compare_extraction` (LoRA weights, slow),
  and the notebooks (GPU). README.md marks each of these ("What needs more than a CPU").
- Found and fixed: `notebooks/build_kaggle_notebook.py` still hard-coded `SEED = 42`, so rebuilding
  the notebook would have silently undone the `CAUSAL_SEED` override that B3 depends on.
- `python scripts/make_report.py` regenerates `results/SUMMARY.md` byte-for-byte.

## Blockers

| # | item | status | reason |
|---|---|---|---|
| B1 | Second annotator for `data/processed/gold_test.json` | open | Labels were drafted with an LLM assistant; no inter-annotator agreement exists. Needs a person. |
| B2 | Verification of `data/test/rag_questions.jsonl` | open | All 36 rows are `"verified": false` (LLM-drafted chains, `docs/rag_questions.md`). No Graph-RAG number may be reported until a person checks them. Graph-RAG itself is not implemented. |
| B3 | Second-seed rerun of the XLM-R+LoRA tagger | open | Needs a Kaggle GPU (`docs/lora_rerun_seed.md`). Strict span F1 0.527 is from a single run (seed 42), so run-to-run variance is unknown. |
| B4 | SemEval-2010 Task 8 redistribution license | open | The Hugging Face card `SemEvalWorkshop/sem_eval_2010_task_8` states no license ("More Information Needed"). The repo redistributes derived files: `data/processed/semeval_train.jsonl`, `semeval_test.jsonl`, `kaggle_data/semeval_cause_effect_train.jsonl`. The author must check the original task's terms, or remove these files and keep only the download scripts. CNC V2 is CC0-1.0 (checked in its repository's `LICENSE`). The base models are licensed MIT (`xlm-roberta-base`) and Apache-2.0 (`paraphrase-multilingual-MiniLM-L12-v2`), per their model cards. |
| B5 | Entity-resolution thresholds are not reproducible | open | `data/entity_thresholds.json` (high 0.81, low 0.56, in-sample merge F1 0.857) was written by an earlier version of `scripts/tune_entity_thresholds.py`. The current script prints high 0.50, low 0.50, F1 0.868 on the same 49 pairs. That is the lowest point of a plateau, and it would merge "deforestation / reforestation". Writing it would change runtime behavior, and fixing the tuning rule is a design decision, so the committed thresholds were left unchanged. |
| B6 | No license for the project's own code | open | There is no `LICENSE` file. The author has to choose one. |
| B7 | Personal identifier in a result file | open | `models/xlmr_cause_effect_lora/run_card.json`, line 4206 (`data_dir`), contains a Kaggle account name in the dataset path. Keep it or redact it: the author's call. |
| B8 | LoRA weights are not distributable from git | open | `adapter_model.safetensors` and `tokenizer.json` are git-ignored as large binaries. Every LoRA number (`results/extraction_comparison.json`, the `lora` latency row) therefore needs files from the Kaggle output. Choosing a distribution channel (e.g. a release asset) is the author's decision. |
| B9 | Removed papers stay in git history | open | `2411.10371v5.pdf` (arXiv non-exclusive distribution license) and `2509.07122v1.pdf` (CC BY 4.0) were untracked in this audit and git-ignored, and the local copies were kept. History was not rewritten (audit rule), so earlier commits still contain them. |

## Known gaps (not blockers)

| item | status | reason |
|---|---|---|
| Graph-RAG retrieval | open | Not implemented; the goal stated in CLAUDE.md. |
| Model-based NLI verification | open | Only the lexical overlap check `src/nli.py` exists, with no labeled evaluation set. |
| Held-out English extraction recall | open | Rules on `en_test.jsonl` (87 sentences, held out): pair recall 0.00 (strict) and 0.02 (overlap). The target (overlap recall >= 0.35 at precision >= 0.75) is met only on the dev set `gold_test.json`. |
| Russian | open | Marker rules only: no tagger, no hybrid mode, no Russian answer templates. Numbers exist only for the 64-sentence `ru_test.jsonl`. |
| Kazakh | open | Zero-shot experiment only; no data, by design. |
| Answer wording | open | `generate.answer` states hedged edges as certain and does not mention denied relations (CLAUDE.md, Known limitations). |
| LLM-generated training data | open | `scripts/generate_data.py` produced no valid batches; all training data is template-based (300 sentences), and the BiLSTM tagger overfits to it (dev span F1 0.99–1.00 vs held-out overlap F1 0.09–0.28 on `gold_test.json`). |
| Bootstrap resample count | open | The committed CIs use 1000 resamples, while the script default is 2000. This is documented; regenerating with 2000 would move some interval ends by about 0.01. |
| Latency | open | Hardware-dependent. An audit rerun on the same machine differed by 10-20% from `results/latency.json`. |
| Test gaps | open | No dedicated test files for `reasoning.py`, `generate.py`, `scripts/make_template_data.py` or `scripts/review_test_data.py` (CLAUDE.md, Tests). |
| `results/extraction_comparison_old_model.json` | open | Earlier version of the LoRA comparison, cited nowhere; kept for history. |
| PEFT version | open | The adapter was saved with PEFT 0.22.0; the pinned 0.21.3 loads it with an `astra_config` warning. |
