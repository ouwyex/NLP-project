"""Convert SemEval-2010 Task 8 raw files to cause/effect relation JSONL."""
import argparse
import re
from pathlib import Path

from data.prepare.common import write_jsonl

_MARKED = re.compile(r"<e([12])>(.*?)</e\1>", re.DOTALL)


def parse_sentence(marked):
    """Remove SemEval entity tags while preserving entity character spans."""
    out, entities, pos = [], {}, 0
    for match in _MARKED.finditer(marked):
        prefix = marked[pos:match.start()]
        out.append(prefix)
        start = sum(map(len, out))
        entity = match.group(2)
        out.append(entity)
        entities[int(match.group(1))] = (entity, [start, start + len(entity)])
        pos = match.end()
    out.append(marked[pos:])
    sentence = "".join(out).replace("<", "").replace(">", "")
    return sentence, entities


def convert_example(example_id, marked_sentence, relation):
    match = re.fullmatch(r"Cause-Effect\((e[12]),(e[12])\)", relation.strip())
    if not match:
        return None
    sentence, entities = parse_sentence(marked_sentence.strip())
    cause_num, effect_num = (int(match.group(1)[1]), int(match.group(2)[1]))
    cause, cause_span = entities[cause_num]
    effect, effect_span = entities[effect_num]
    return {"id": str(example_id), "doc_id": str(example_id), "sentence": sentence,
            "cause": cause, "effect": effect, "cause_span": cause_span,
            "effect_span": effect_span, "lang": "en", "source": "semeval2010_task8"}


def read_official(path):
    """Read official numbered .txt format (sentence, relation, optional comment)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows, i = [], 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        m = re.match(r"^(\d+)\s+(.*)$", line)
        if not m:
            i += 1
            continue
        example_id, sentence = m.groups()
        i += 1
        if i >= len(lines):
            break
        relation = lines[i].strip()
        i += 1
        row = convert_example(example_id, sentence, relation)
        if row is not None:
            rows.append(row)
        if i < len(lines) and lines[i].startswith("Comment:"):
            i += 1
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", default="data/raw/SemEval2010_task8_training/TRAIN_FILE.TXT")
    p.add_argument("--test", default="data/raw/SemEval2010_task8_testing_keys/TEST_FILE_FULL.TXT")
    p.add_argument("--out-dir", default="data/processed")
    args = p.parse_args(argv)
    for split, source in (("train", args.train), ("test", args.test)):
        if not Path(source).exists():
            print(f"Input not found: {source}. Place the official {split} file there; see data/prepare/README.md")
            continue
        rows = read_official(source)
        output = Path(args.out_dir) / f"semeval_cause_effect_{split}.jsonl"
        write_jsonl(rows, output)
        print(f"{split}: wrote {len(rows)} Cause-Effect rows to {output}")


if __name__ == "__main__":
    main()
