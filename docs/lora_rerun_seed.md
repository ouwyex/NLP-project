# Rerunning the XLM-R + LoRA tagger with a different seed (Kaggle)

The existing adapter in `models/xlmr_cause_effect_lora/` is a single run (`seed=42`,
`run_card.json`). One run tells you nothing about variance across seeds, which the defense rubric
asks about ("number of runs and seeds"). This reruns training with a different seed so you have a
second data point.

`notebooks/train_xlmr_lora.ipynb` now reads the seed from the `CAUSAL_SEED` environment variable
(previously hardcoded to 42), so no notebook edits are needed.

## Steps

1. Open `notebooks/train_xlmr_lora.ipynb` on Kaggle (upload it, or push it with `kaggle kernels
   push` if you use the CLI).
2. Attach the same Kaggle Dataset you used before (the one with `train.jsonl` / `validation.jsonl`
   — `kaggle_data/` in this repo is what was uploaded).
3. Select accelerator **GPU T4 x1** (or P100) in the notebook's settings panel.
4. Before running, set these two environment variables in the first code cell (or as Kaggle
   notebook "Environment variables" if the UI offers it) — add a line right after the existing
   imports, before the cell runs:
   ```python
   import os
   os.environ["CAUSAL_SEED"] = "17"        # any value other than 42
   os.environ["CAUSAL_RUN_ID"] = "seed17"  # keeps this run's checkpoints/output separate from "default"
   ```
5. Run all cells. Expect roughly the same ~16 minutes on a T4 as the original run (15 epochs,
   early stopping patience 4, so it may finish sooner).
6. The notebook writes `run_card.json`, `test_metrics.json`, `training_history.json`,
   `error_analysis.json`, `test_predictions.jsonl`, the adapter weights, and a zip, all under
   `/kaggle/working/xlmr_cause_effect_lora` (and `/kaggle/working/xlmr_checkpoints_seed17` for
   checkpoints). Download that output folder.

## Bringing the new run back into this repo

Keep both runs distinguishable — do not overwrite `models/xlmr_cause_effect_lora/`:

```powershell
# from the downloaded Kaggle output
mkdir models\xlmr_cause_effect_lora_seed17
# copy run_card.json, test_metrics.json, training_history.json, error_analysis.json,
# test_predictions.jsonl, README.md (skip adapter_model.safetensors / tokenizer.json —
# .gitignore already excludes those as large binaries; keep them locally only if you need
# to actually load that checkpoint for inference)
```

Then compare `models/xlmr_cause_effect_lora/test_metrics.json` (seed 42) against
`models/xlmr_cause_effect_lora_seed17/test_metrics.json` (seed 17) and add a row to
`docs/metrics_passport.md` under the LoRA section showing both seeds' strict F1 side by side —
that is the actual "variance across seeds" evidence the rubric is asking for, and it is the one
piece of this plan that needed a real GPU, which is why it was left for you to run.
