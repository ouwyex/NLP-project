"""Generate synthetic causal / non-causal sentences with Claude (train/dev only).

This is the ONLY module in the project allowed to call the Anthropic API.
gold.json is never sent to the model and its texts are excluded from the output,
so the evaluation fixture cannot leak into generated training data.

Usage:
    python scripts/generate_data.py --dry-run          # plan + one sample prompt, no API calls
    python scripts/generate_data.py --limit 1          # one batch of 20 sentences (live call)
    python scripts/generate_data.py                    # all 75 batches (1500 sentences)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CACHE_PATH = RAW_DIR / "cache.jsonl"
OUT_PATH = ROOT / "data" / "processed" / "synthetic_llm.jsonl"  # separate from template data
GOLD_PATH = ROOT / "data" / "processed" / "gold.json"

MODEL = "claude-haiku-5-5"
BATCH_SIZE = 10
N_TOTAL = 300
N_NEG_PER_BATCH = 2  # 2 of 10 per batch -> 20% negatives overall
MAX_TOKENS = 3000
DEFAULT_BUDGET = 600_000  # input + output tokens, counted across all runs via the cache

TOPICS = [
    "economics", "climate", "public health", "traffic", "software systems",
    "biology", "education", "sports", "cooking", "personal finance",
    "urban planning", "ecology", "workplace", "astronomy", "chemistry",
    "agriculture", "history", "psychology", "energy", "housing",
]

CONSTRUCTIONS = [
    "X causes Y",
    "X leads to Y",
    "X results in Y",
    "Y because of X",
    "Y due to X",
    "X, therefore Y",
    "X, thus Y",
    "Because of X, Y",
]


def batch_specs(n_total: int = N_TOTAL) -> list[tuple[str, str]]:
    """Return (cache_key, prompt) for every batch, deterministically."""
    n_pos = BATCH_SIZE - N_NEG_PER_BATCH
    specs = []
    for b in range(n_total // BATCH_SIZE):
        topic = TOPICS[b % len(TOPICS)]
        cons = [CONSTRUCTIONS[(b + k) % len(CONSTRUCTIONS)] for k in range(n_pos)]
        prompt = (
            f"(Batch {b + 1} of {n_total // BATCH_SIZE}; make sentences distinct from typical examples.)\n"
            f"Write {BATCH_SIZE} short English sentences about {topic}.\n"
            f"- {n_pos} sentences must state an EXPLICIT cause-effect relation. "
            f"Use these constructions, one per sentence, in this order:\n"
            + "\n".join(f"  {i + 1}. {c}" for i, c in enumerate(cons))
            + "\n"
            f"- {N_NEG_PER_BATCH} sentences must be NON-causal: plain facts or temporal "
            f"sequences (using words like 'after', 'while', 'before', 'and'), with no "
            f"cause-effect meaning.\n"
            "Each sentence should be 5-20 words.\n\n"
            "Return ONLY a JSON array of objects with keys \"text\", \"cause\", \"effect\", \"trigger\".\n"
            "For causal sentences: \"cause\" and \"effect\" are phrases copied verbatim from \"text\"; "
            "\"trigger\" is the verbatim causal word/phrase (e.g. \"causes\", \"leads to\", \"because of\").\n"
            "For non-causal sentences: set \"cause\", \"effect\", \"trigger\" to null.\n"
            "No commentary, no markdown."
        )
        key = hashlib.sha256((MODEL + "\n" + prompt).encode("utf-8")).hexdigest()[:16]
        specs.append((key, prompt))
    return specs


def parse_items(raw: str) -> tuple[list[dict], list[str]]:
    """Parse and validate a model response. Returns (valid_items, error_messages)."""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        data = json.loads(s)
    except json.JSONDecodeError as exc:
        return [], [f"json: {exc.msg}"]
    if not isinstance(data, list):
        return [], ["top-level value is not a list"]
    items, errors = [], []
    for obj in data:
        item, err = validate_item(obj)
        if item is not None:
            items.append(item)
        else:
            errors.append(err)
    return items, errors


def validate_item(obj) -> tuple[dict | None, str | None]:
    if not isinstance(obj, dict):
        return None, "item is not an object"
    text = obj.get("text")
    if not isinstance(text, str) or not (5 <= len(text.strip()) <= 300):
        return None, "bad text"
    text = text.strip()
    cause, effect, trigger = obj.get("cause"), obj.get("effect"), obj.get("trigger")
    if cause is None and effect is None and trigger is None:
        return {"text": text, "cause": None, "effect": None, "trigger": None}, None
    for name, value in (("cause", cause), ("effect", effect), ("trigger", trigger)):
        if not isinstance(value, str) or not value.strip():
            return None, f"bad {name}"
        if value.strip().lower() not in text.lower():
            return None, f"{name} not verbatim in text"
    if cause.strip().lower() == effect.strip().lower():
        return None, "cause == effect"
    return {
        "text": text,
        "cause": cause.strip(),
        "effect": effect.strip(),
        "trigger": trigger.strip(),
    }, None


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", "", text.lower()).split())


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    records = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                records[rec["key"]] = rec
    return records


def tokens_spent(cache: dict[str, dict]) -> int:
    return sum(r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in cache.values())


def make_client():
    try:
        import anthropic
    except ImportError:
        sys.exit("The 'anthropic' package is not installed: pip install anthropic")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Set it or use --dry-run.")
    return anthropic.Anthropic()


def run(
    limit: int | None = None,
    dry_run: bool = False,
    budget: int = DEFAULT_BUDGET,
    cache_path: Path = CACHE_PATH,
    out_path: Path = OUT_PATH,
    gold_path: Path = GOLD_PATH,
    client=None,
) -> int:
    specs = batch_specs()
    if limit is not None:
        specs = specs[:limit]

    if dry_run:
        rough_input = sum(len(p) for _, p in specs) // 4
        print(f"Dry run: {len(specs)} batch(es) = {len(specs) * BATCH_SIZE} sentences.")
        print(f"Model: {MODEL}, max_tokens={MAX_TOKENS}, budget={budget} tokens (input+output).")
        print(f"Worst-case output tokens: {len(specs) * MAX_TOKENS}; rough input tokens: {rough_input}.")
        print("\n--- sample prompt (batch 1) ---\n" + specs[0][1])
        return 0

    cache = load_cache(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Drop failed batches from the cache so they are retried on this run.
    invalid = [k for k, r in cache.items() if r["status"] != "ok"]
    if invalid:
        cache = {k: r for k, r in cache.items() if r["status"] == "ok"}
        with cache_path.open("w", encoding="utf-8") as f:
            for rec in cache.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Removed {len(invalid)} invalid cache record(s); they will be retried.")
    spent = tokens_spent(cache)
    print(f"Cache: {len(cache)} records, {spent} tokens already spent.")

    api_calls = 0
    for key, prompt in specs:
        if key in cache and cache[key]["status"] == "ok":
            continue
        if spent >= budget:
            print(f"STOP: token budget reached ({spent} >= {budget}).")
            break
        if client is None:
            client = make_client()
        resp = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            thinking={"type": "disabled"},
            messages=[{"role": "user", "content": prompt}],
        )
        api_calls += 1
        block_types = [getattr(b, "type", "?") for b in resp.content]
        raw = "".join(getattr(b, "text", "") for b in resp.content)
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        items, errors = parse_items(raw)
        if resp.stop_reason == "max_tokens":
            errors.append("response truncated at max_tokens")
            items = []
        status = "ok" if items else "invalid"
        rec = {"key": key, "status": status, "usage": usage, "items": items, "errors": errors,
               "stop_reason": resp.stop_reason, "block_types": block_types}
        if status == "invalid":
            rec["raw"] = raw
        with cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cache[key] = rec
        spent += usage["input_tokens"] + usage["output_tokens"]
        print(f"batch {key}: {status}, valid={len(items)}, rejected={len(errors)}, "
              f"stop={resp.stop_reason}, blocks={block_types}, "
              f"tokens={usage['input_tokens'] + usage['output_tokens']}, total_spent={spent}")

    # Assemble output: only batches in this run's spec list, validated, deduplicated,
    # and free of any text that appears in the gold fixture.
    gold_texts = set()
    if gold_path.exists():
        with gold_path.open(encoding="utf-8") as f:
            gold_texts = {_norm(ex["text"]) for ex in json.load(f)}
    seen, rows, dropped_gold, dropped_dup = set(), [], 0, 0
    for key, _ in specs:
        rec = cache.get(key)
        if not rec or rec["status"] != "ok":
            continue
        for item in rec["items"]:
            n = _norm(item["text"])
            if n in gold_texts:
                dropped_gold += 1
            elif n in seen:
                dropped_dup += 1
            else:
                seen.add(n)
                rows.append({**item, "source": "llm"})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_neg = sum(1 for r in rows if r["cause"] is None)
    print(f"API calls this run: {api_calls}. Total tokens spent (all runs): {spent}.")
    print(f"Wrote {len(rows)} sentences to {out_path} "
          f"({n_neg} negative, dropped {dropped_dup} duplicates, {dropped_gold} gold overlaps).")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None, help="only the first N batches of 20")
    p.add_argument("--dry-run", action="store_true", help="print plan and sample prompt; no API calls")
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="stop at this many input+output tokens")
    args = p.parse_args(argv)
    return run(limit=args.limit, dry_run=args.dry_run, budget=args.budget)


if __name__ == "__main__":
    sys.exit(main())
