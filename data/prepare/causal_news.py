"""Convert a local Causal News Corpus export to the shared relation JSONL.

Expected input: JSONL (one relation per line) or JSON array of objects. Each
row needs sentence/text, cause, and effect. Optional id, doc_id, lang and
cause_start/effect_start char offsets are preserved. See data/prepare/README.md.
"""
import argparse
import json
from pathlib import Path

from data.prepare.common import SCHEMA, span_from_text, write_jsonl


def convert_row(row, index):
    sentence = row.get("sentence", row.get("text"))
    cause, effect = row.get("cause"), row.get("effect")
    if not isinstance(sentence, str) or not isinstance(cause, str) or not isinstance(effect, str):
        raise ValueError(f"row {index}: expected sentence/text, cause and effect strings")
    cs = span_from_text(sentence, cause, row.get("cause_start"))
    es = span_from_text(sentence, effect, row.get("effect_start"))
    if cs is None or es is None:
        raise ValueError(f"row {index}: cause/effect phrase not found verbatim in sentence")
    return {"id": str(row.get("id", index)), "doc_id": str(row.get("doc_id", row.get("document_id", row.get("id", index)))),
            "sentence": sentence, "cause": cause, "effect": effect, "cause_span": cs,
            "effect_span": es, "lang": row.get("lang", row.get("language", "en")),
            "source": "causal_news"}


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return None
    content = path.read_text(encoding="utf-8")
    try:
        data = json.loads(content)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return [json.loads(line) for line in content.splitlines() if line.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/raw/causal_news.jsonl")
    p.add_argument("--output", default="data/processed/causal_news.jsonl")
    args = p.parse_args(argv)
    rows = read_rows(args.input)
    if rows is None:
        print(f"Input not found: {args.input}. Place a JSONL/JSON export there; see data/prepare/README.md")
        return
    converted = [convert_row(row, i) for i, row in enumerate(rows, 1)]
    write_jsonl(converted, args.output)
    print(f"Wrote {len(converted)} relations to {args.output}")


if __name__ == "__main__":
    main()
