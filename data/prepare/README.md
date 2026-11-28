# Corpus preparation

Prepared data is written as JSONL with the fields `id`, `doc_id`, `sentence`, `cause`, `effect`,
`cause_span`, `effect_span`, `lang`, `source` (`common.py`, `SCHEMA`). Spans are half-open
character ranges `[start, end)` in `sentence`.

## Causal News Corpus

The corpus source files are not in the repository. Put an export in `data/raw/causal_news.jsonl`
(one relation per line) or a JSON array of objects in `data/raw/causal_news.json`. Required fields
per row: `sentence` (or `text`), `cause`, `effect`; optional: `id`, `doc_id` (or `document_id`),
`lang` (or `language`), `cause_start`, `effect_start`. Cause and effect phrases must appear verbatim
in the sentence; the optional start offsets pick the right occurrence.

```powershell
python -m data.prepare.causal_news
```

If the file is missing, the script prints the expected path and exits without an error.

For the Kaggle training data, `scripts/prepare_kaggle_cnc.py` converts the official CNC V2 CSV files
directly (see `kaggle_data/README.md`).

## SemEval-2010 Task 8

The corpus source files are not in the repository. Copy the official `TRAIN_FILE.TXT` to
`data/raw/SemEval2010_task8_training/TRAIN_FILE.TXT` and `TEST_FILE_FULL.TXT` to
`data/raw/SemEval2010_task8_testing_keys/TEST_FILE_FULL.TXT`. The original format is expected: a
number and a sentence with `<e1>…</e1>`, `<e2>…</e2>` markers on one line, then the relation on the
next. Only `Cause-Effect(e1,e2)` and `Cause-Effect(e2,e1)` are kept; in the first case e1 is the
cause, in the second it is the effect.

```powershell
python -m data.prepare.semeval
```

Outputs: `data/processed/semeval_cause_effect_train.jsonl` and `..._test.jsonl`. `--train`,
`--test`, `--out-dir` can be set; a missing split is skipped.

## BIO for XLM-R

The converter needs a fast tokenizer and loads XLM-R by default (network download on first use).
BIO labels: `O`, `B-CAUSE`, `I-CAUSE`, `B-EFFECT`, `I-EFFECT`. The first subtoken gets the word's
label, later subtokens of the same word get `-100`; special tokens also get `-100`.

```powershell
python -m data.prepare.bio --input data/processed/semeval_cause_effect_train.jsonl --output data/processed/semeval_bio_train.jsonl
```
