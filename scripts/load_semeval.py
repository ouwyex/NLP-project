"""Download SemEval-2010 Task 8 (HuggingFace) and write binary cause-effect splits.

Label 1 = Cause-Effect (either direction), 0 = any other relation.
<e1>/<e2> entity markers are stripped from the sentence text.

    python scripts/load_semeval.py
"""
import json
import re
from pathlib import Path

from datasets import load_dataset

REPO = "SemEvalWorkshop/sem_eval_2010_task_8"
OUT_DIR = Path("data/processed")
MARKER = re.compile(r"</?e[12]>")


def strip_markers(text: str) -> str:
    return re.sub(r"\s+", " ", MARKER.sub("", text)).strip()


def convert(split, names):
    rows = []
    for ex in split:
        label_name = names[ex["relation"]]
        rows.append({
            "text": strip_markers(ex["sentence"]),
            "label": int(label_name.startswith("Cause-Effect")),
            "relation": label_name,
        })
    return rows


def main():
    ds = load_dataset(REPO)
    names = ds["train"].features["relation"].names
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, fname in (("train", "semeval_train.jsonl"), ("test", "semeval_test.jsonl")):
        rows = convert(ds[split], names)
        with open(OUT_DIR / fname, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pos = sum(r["label"] for r in rows)
        print(f"{fname}: {len(rows)} rows, positive (Cause-Effect) = {pos}, negative = {len(rows) - pos}")


if __name__ == "__main__":
    main()
