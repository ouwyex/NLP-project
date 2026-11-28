# Kaggle data for the XLM-R + LoRA tagger

## Files

| file | rows | content |
|---|---|---|
| `train.jsonl` | 2257 | CNC V2 / RECESS labeled `train_subtask2.csv`, one cause-effect relation per row |
| `validation.jsonl` | 249 | CNC V2 official labeled `dev_subtask2.csv` |
| `semeval_cause_effect_train.jsonl` | 1003 | SemEval-2010 Task 8 **train** Cause-Effect pairs with entity spans (built by `scripts/download_semeval_spans.py`); spans are short noun phrases, like those in `gold_test` |
| `negatives_train.jsonl` | 1606 | non-causal CNC V2 sentences (`label=0` from `train_subtask1.csv` and `dev_subtask1.csv`), every token `O`; without them the model saw no negative examples |

The corpus test files were not used. A check by `doc_id` confirmed that no document appears in
more than one part. Each row holds the source sentence, character-level Cause/Effect spans
`[start, end)` and a document ID. `ARG0` is mapped to Cause and `ARG1` to Effect; repeated
relations within a sentence stay separate rows.

`causal-bio.zip` (the four JSONL files in one archive for upload to a Kaggle Dataset) and any other
local archives here are not in git: `*.zip` is git-ignored.

## Sources and licenses

- Causal News Corpus V2 / RECESS: [official repository](https://github.com/tanfiona/CausalNewsCorpus),
  folder `data/V2`. The repository is licensed CC0-1.0 (its `LICENSE` file); it states no separate
  license for V2.
- SemEval-2010 Task 8: downloaded from the Hugging Face dataset
  `SemEvalWorkshop/sem_eval_2010_task_8`. Its dataset card states no license
  ("Licensing Information: More Information Needed"). Redistribution terms are therefore
  **unclear**; see `docs/SUBMISSION_STATUS.md`.

## Running on Kaggle

Upload the JSONL files to the root of a Kaggle Dataset, attach it to
`notebooks/train_xlmr_lora.ipynb` and choose **Run All** on a GPU. The folder name under
`/kaggle/input` must match `DATA_DIR` in the notebook (`causal-bio` by default, overridable with
`CAUSAL_DATA_DIR`).

The CNC files can be rebuilt from a downloaded copy of the official repository:

```powershell
python scripts/prepare_kaggle_cnc.py --source-dir path/to/CausalNewsCorpus/data/V2 --output-dir kaggle_data
```

The SemEval span file can be rebuilt from the original training file or from Hugging Face
(network download):

```powershell
python -m data.prepare.semeval --train path/to/TRAIN_FILE.TXT --out-dir kaggle_data
python scripts/download_semeval_spans.py --out-dir kaggle_data
```

`data/processed/semeval_train.jsonl` is a classification export without Cause/Effect boundaries and
cannot be used for token labeling. Use SemEval train only; never add SemEval test.

The notebook saves a checkpoint after every epoch in `/kaggle/working` and resumes from the last
complete checkpoint. The final adapter archive is saved there too. `src/model_tagger.py` loads the
unpacked adapter and returns `(cause, effect)` pairs for the `evaluate_predictions` interface.

## BIO labels and metrics

The notebook aligns the character spans with tokens and builds BIO labels. Non-initial subtokens of
a word are excluded from the loss; words labeled both Cause and Effect are ignored. seqeval metrics
are computed on the validation split with exact BIO-span match.
