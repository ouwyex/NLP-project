"""Convert the public CNC V2 span annotations into Kaggle train/validation JSONL.

Usage:
  python scripts/prepare_kaggle_cnc.py --source-dir path/to/CausalNewsCorpus/data/V2 \
      --output-dir kaggle_data

Uses the labeled Subtask 2 train and dev files only. The held-out test files are
not included. ARG0 is the Cause and ARG1 is the Effect in the RECESS annotation.
"""
import argparse
import csv
import json
import re
from pathlib import Path


TAG = re.compile(r"</?(?:ARG[01]|SIG\d+)>|<[^>]+>")


def parse_marked(marked):
    """Strip annotation tags while returning character spans for ARG0/ARG1."""
    parts, spans, stack = [], {"ARG0": [], "ARG1": []}, []
    cursor = plain_len = 0
    for match in TAG.finditer(marked):
        chunk = marked[cursor:match.start()]
        parts.append(chunk)
        plain_len += len(chunk)
        tag = match.group()
        closing = tag.startswith("</")
        name = tag[2:-1] if closing else tag[1:-1]
        if name in spans:
            if closing:
                if not stack or stack[-1][0] != name:
                    raise ValueError(f"Unbalanced annotation markup near {tag!r}")
                open_name, start = stack.pop()
                spans[open_name].append([start, plain_len])
            else:
                stack.append((name, plain_len))
        cursor = match.end()
    parts.append(marked[cursor:])
    sentence = "".join(parts)
    if stack:
        raise ValueError("Unclosed ARG annotation")
    return sentence, spans


def load_split(path, split_name):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            sentence, spans = parse_marked(row["text_w_pairs"])
            if len(spans["ARG0"]) != 1 or len(spans["ARG1"]) != 1:
                raise ValueError(f"{row['index']}: expected one ARG0 and one ARG1")
            if sentence != row["text"]:
                raise ValueError(f"{row['index']}: marked text differs from source text")
            cause_span, effect_span = spans["ARG0"][0], spans["ARG1"][0]
            rows.append({
                "id": row["index"], "doc_id": f"cnc:{row['doc_id']}",
                "sentence": sentence,
                "cause": sentence[cause_span[0]:cause_span[1]],
                "effect": sentence[effect_span[0]:effect_span[1]],
                "cause_span": cause_span, "effect_span": effect_span,
                "lang": "en", "source": f"cnc_v2_{split_name}",
            })
    return rows


def write_jsonl(rows, path):
    with Path(path).open("w", encoding="utf-8", newline="\n") as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, help="Directory containing CNC V2 CSV files")
    parser.add_argument("--output-dir", default="kaggle_data")
    args = parser.parse_args()
    source, output = Path(args.source_dir), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train = load_split(source / "train_subtask2.csv", "train")
    validation = load_split(source / "dev_subtask2.csv", "dev")
    train_docs = {row["doc_id"] for row in train}
    validation_docs = {row["doc_id"] for row in validation}
    overlap = train_docs & validation_docs
    if overlap:
        raise ValueError(f"CNC train/dev document leakage: {sorted(overlap)[:5]}")
    write_jsonl(train, output / "train.jsonl")
    write_jsonl(validation, output / "validation.jsonl")
    print(f"train: {len(train)} relations; validation: {len(validation)} relations")
    print(f"document overlap: {len(overlap)}")


if __name__ == "__main__":
    main()
