"""Download SemEval-2010 Task 8 (train only) and write Cause-Effect span rows.

Output rows follow data/prepare/common.SCHEMA, so the Kaggle notebook picks the file
up as `semeval_cause_effect_train.jsonl`. The test split is deliberately not written.

    python scripts/download_semeval_spans.py --out-dir kaggle_data
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset

from data.prepare.common import write_jsonl
from data.prepare.semeval import convert_example

REPO = "SemEvalWorkshop/sem_eval_2010_task_8"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="kaggle_data")
    args = p.parse_args(argv)
    train = load_dataset(REPO, split="train")
    names = train.features["relation"].names
    rows = []
    for i, ex in enumerate(train):
        row = convert_example(i, ex["sentence"], names[ex["relation"]])
        if row is not None:
            rows.append(row)
    out = Path(args.out_dir) / "semeval_cause_effect_train.jsonl"
    write_jsonl(rows, out)
    print(f"wrote {len(rows)} Cause-Effect rows to {out}")


if __name__ == "__main__":
    main()
