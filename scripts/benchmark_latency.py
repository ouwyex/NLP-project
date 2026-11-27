"""CPU latency and throughput benchmark for the three extraction methods.

Measures per-sentence wall-clock latency (after a warm-up call that is excluded, so the first-call
cost of loading a model/pipeline is not counted) for:

- ``rules``: the hand-written spaCy rule extractor (src.extract via src.extractors).
- ``tagger``: the BiLSTM span tagger (models/tagger.pt).
- ``lora``: the Kaggle XLM-R + LoRA tagger (models/xlmr_cause_effect_lora, src.model_tagger).

All runs are single-sentence, single-threaded CPU inference (no batching, no GPU): this is the
latency of answering one question through the pipeline, not a throughput-optimized batch server.
Hardware and environment are recorded in the output JSON because these numbers are meaningless
without them (CLAUDE.md working rule 4).

Usage: python scripts/benchmark_latency.py [--n 50] [--output results/latency.json]
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATA_PATH = "data/processed/gold_test.json"


def _sentences(path: str, n: int) -> list[str]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    texts = [r["text"] for r in records]
    out = []
    while len(out) < n:
        out.extend(texts)
    return out[:n]


def _time_calls(fn, sentences: list[str]) -> list[float]:
    fn(sentences[0])  # warm-up: excludes one-time model/pipeline load cost
    times = []
    for text in sentences:
        start = time.perf_counter()
        fn(text)
        times.append(time.perf_counter() - start)
    return times


def _stats(times: list[float]) -> dict:
    times_ms = sorted(t * 1000 for t in times)
    n = len(times_ms)
    return {
        "n": n,
        "mean_ms": statistics.mean(times_ms),
        "median_ms": statistics.median(times_ms),
        "p95_ms": times_ms[min(n - 1, int(0.95 * n))],
        "min_ms": times_ms[0],
        "max_ms": times_ms[-1],
        "throughput_sentences_per_sec": n / sum(times),
    }


def bench_rules(sentences: list[str]) -> dict:
    from src.extractors import extract_pairs
    from src.preprocess import parse

    return _stats(_time_calls(lambda t: extract_pairs(parse(t), "rules"), sentences))


def bench_tagger(sentences: list[str], model_path: str = "models/tagger.pt") -> dict:
    from src.extractors import extract_pairs
    from src.preprocess import parse

    return _stats(_time_calls(lambda t: extract_pairs(parse(t), "tagger", model_path), sentences))


def bench_lora(sentences: list[str], adapter_path: str = "models/xlmr_cause_effect_lora") -> dict:
    from src.model_tagger import ModelTagger

    tagger = ModelTagger(adapter_path, device="cpu")
    return _stats(_time_calls(tagger.extract_pairs, sentences))


def environment_info() -> dict:
    import torch

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "note": "single-sentence, single-threaded CPU inference; not a batched/GPU throughput number",
    }


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50, help="number of sentences to time (cycled from gold_test.json)")
    ap.add_argument("--data", default=DATA_PATH)
    ap.add_argument("--methods", nargs="+", default=["rules", "tagger", "lora"],
                    choices=["rules", "tagger", "lora"])
    ap.add_argument("--output", default="results/latency.json")
    args = ap.parse_args(argv)

    sentences = _sentences(args.data, args.n)
    benches = {"rules": bench_rules, "tagger": bench_tagger, "lora": bench_lora}
    result = {"environment": environment_info(), "sample": {"path": args.data, "n": args.n}, "methods": {}}
    for name in args.methods:
        try:
            result["methods"][name] = benches[name](sentences)
        except Exception as exc:  # e.g. missing checkpoint / optional deps for a method
            result["methods"][name] = {"error": str(exc)}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{'method':<10}{'median_ms':>12}{'p95_ms':>10}{'throughput/s':>14}")
    for name, m in result["methods"].items():
        if "error" in m:
            print(f"{name:<10}  error: {m['error']}")
        else:
            print(f"{name:<10}{m['median_ms']:>12.2f}{m['p95_ms']:>10.2f}{m['throughput_sentences_per_sec']:>14.2f}")
    print(f"\nSaved {output}")
    return result


if __name__ == "__main__":
    main()
