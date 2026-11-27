"""Interactively review bilingual causal test JSONL files.

Keys: y accepts, n deletes, e edits the current record as JSON, q saves and quits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = (ROOT / "data/test/en_test.jsonl", ROOT / "data/test/ru_test.jsonl")


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def review(path: Path) -> None:
    rows = read_rows(path)
    kept: list[dict] = []
    print(f"\n{path.relative_to(ROOT)} — {len(rows)} записей")
    for index, row in enumerate(rows, 1):
        print(f"\n[{index}/{len(rows)}] doc_id={row['doc_id']}")
        print(row["text"])
        print(json.dumps({k: row[k] for k in ("cause", "effect", "polarity", "negated", "hedged")},
                         ensure_ascii=False, indent=2))
        while True:
            choice = input("y принять / n удалить / e исправить / q сохранить и выйти: ").strip().lower()
            if choice in {"y", "n", "e", "q"}:
                break
        if choice == "y":
            row["verified"] = True
            kept.append(row)
        elif choice == "e":
            print("Введите полный JSON записи; Enter оставляет исходную запись.")
            replacement = input("> ").strip()
            if replacement:
                try:
                    updated = json.loads(replacement)
                    if not isinstance(updated, dict) or not isinstance(updated.get("text"), str):
                        raise ValueError("нужен JSON-объект с полем text")
                    updated["verified"] = True
                    kept.append(updated)
                except (json.JSONDecodeError, ValueError) as exc:
                    print(f"Ошибка: {exc}; исходная запись оставлена.")
                    kept.append(row)
            else:
                kept.append(row)
        if choice == "q":
            kept.extend(rows[index - 1:])
            break
    write_rows(path, kept)
    print(f"Сохранено {len(kept)} записей.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="JSONL files (defaults to EN and RU sets)")
    args = parser.parse_args()
    for path in args.files or FILES:
        review(path.resolve())


if __name__ == "__main__":
    main()
