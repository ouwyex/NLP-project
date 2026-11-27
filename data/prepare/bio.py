"""Create XLM-R fast-tokenizer BIO alignments from shared relation JSONL."""
import argparse
import json
from pathlib import Path

LABELS = ["O", "B-CAUSE", "I-CAUSE", "B-EFFECT", "I-EFFECT"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}


def span_to_bio(sentence, cause_span, effect_span, tokenizer):
    encoded = tokenizer(sentence, return_offsets_mapping=True, add_special_tokens=True)
    offsets = encoded["offset_mapping"]
    labels = [-100 if a == b else LABEL2ID["O"] for a, b in offsets]
    for span, prefix in ((cause_span, "CAUSE"), (effect_span, "EFFECT")):
        if not span or len(span) != 2 or span[0] >= span[1]:
            raise ValueError(f"invalid {prefix.lower()} span: {span}")
        hit = [i for i, (a, b) in enumerate(offsets) if a < span[1] and b > span[0]]
        if not hit or offsets[hit[0]][0] > span[0] or offsets[hit[-1]][1] < span[1]:
            raise ValueError(f"span {span} does not align to tokenizer offsets")
        labels[hit[0]] = LABEL2ID[f"B-{prefix}"]
        previous_word = _word_start(sentence, offsets[hit[0]][0])
        for i in hit[1:]:
            a, _ = offsets[i]
            word_start = _word_start(sentence, a)
            if word_start != previous_word:
                labels[i] = LABEL2ID[f"I-{prefix}"]
                previous_word = word_start
            else:
                labels[i] = -100  # continuation subtoken
    return encoded, labels


def _word_start(sentence, char_offset):
    """Start offset of whitespace-delimited word containing a token offset."""
    start = char_offset
    while start > 0 and not sentence[start - 1].isspace():
        start -= 1
    return start


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer", default="xlm-roberta-base")
    args = p.parse_args(argv)
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install transformers to tokenize: pip install transformers") from exc
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if not tokenizer.is_fast:
        raise SystemExit("A fast tokenizer is required for offset mapping")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.input, encoding="utf-8") as src, out.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            enc, labels = span_to_bio(row["sentence"], row["cause_span"], row["effect_span"], tokenizer)
            result = {"id": row["id"], "doc_id": row["doc_id"], "sentence": row["sentence"],
                      "input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}
            dst.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Wrote XLM-R token labels to {out}")


if __name__ == "__main__":
    main()
