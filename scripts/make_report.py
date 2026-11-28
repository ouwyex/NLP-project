"""Collect results/*.json into results/SUMMARY.md.

Every table states its sample, matching criterion and averaging, and every section whose result
file is missing says "not measured" instead of printing a number. Nothing is recomputed here: the
numbers are exactly those in the JSON files (rerun the scripts named in each section to refresh
them).

Usage: python scripts/make_report.py [--results results] [--output results/SUMMARY.md]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

NOT_MEASURED = "_not measured_ (result file missing: `{}`)"

SMALL_SAMPLE_NOTE = ("Samples are small (64-90 sentences, 39-56 gold pairs): a difference of a few F1 "
                     "points is a tendency, not a conclusion. Use the bootstrap intervals below.")

EXTRACTION_LABELS = {
    "rules_v2": "rules",
    "model": "XLM-R+LoRA (span threshold 0.7)",
    "model_no_threshold": "XLM-R+LoRA (no threshold)",
    "hybrid": "hybrid: rules, then XLM-R+LoRA",
}
SAMPLE_LABELS = {
    "en_gold_test": "gold_test.json (en) — dev: its error analysis shaped the rules",
    "en_test": "en_test.jsonl (en) — held out",
    "ru_test": "ru_test.jsonl (ru) — held out; LoRA is zero-shot here (trained on English only)",
}


def _load(results: Path, name: str):
    path = results / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _f(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def extraction_section(results: Path) -> list[str]:
    lines = ["## 1. Cause/effect extraction (pair level)", ""]
    data = _load(results, "extraction_comparison.json")
    if data is None:
        return lines + [NOT_MEASURED.format("extraction_comparison.json"), ""] + bootstrap_rows(results)
    lines += ["| method | sample | n sentences | gold pairs | criterion | P | R | F1 | tp | fp | fn |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for method, per_sample in data["methods"].items():
        for sample, crits in per_sample.items():
            info = data["samples"][sample]
            for crit in ("strict", "overlap"):
                m = crits[crit]
                lines.append(f"| {EXTRACTION_LABELS.get(method, method)} | {SAMPLE_LABELS.get(sample, sample)} | "
                             f"{info['n_sentences']} | {info['n_gold_pairs']} | {crit} | {_f(m['precision'])} | "
                             f"{_f(m['recall'])} | {_f(m['f1'])} | {m['tp']} | {m['fp']} | {m['fn']} |")
    goal = data.get("goal", {})
    lines += ["",
              "Criterion: a pair matches when cause AND effect match, one-to-one per sentence, micro-averaged "
              "over sentences. `strict` = identical normalized tokens; `overlap` = shared tokens / longer "
              "phrase >= 0.5 on both sides (`eval/evaluate_extraction.py`). Source: "
              "`results/extraction_comparison.json` (`eval/compare_extraction.py`).", ""]
    if goal:
        met = [k for k, v in goal.items() if isinstance(v, dict) and v.get("met")]
        lines += [f"Target as recorded in that file: {goal.get('target')}. Met by: "
                  f"{', '.join(EXTRACTION_LABELS.get(k, k) for k in met) or 'none'}. "
                  "gold_test is a dev set, so meeting the target there is optimistic; the held-out "
                  "en_test rows above are the honest check, and no method comes close to it there.", ""]
    lines += [SMALL_SAMPLE_NOTE, ""]
    lines += bootstrap_rows(results)
    return lines


def bootstrap_rows(results: Path) -> list[str]:
    files = sorted(results.glob("bootstrap_rules_*.json"))
    if not files:
        return [NOT_MEASURED.format("bootstrap_rules_*.json"), ""]
    lines = ["95% bootstrap confidence intervals for the rules extractor (`eval/bootstrap_ci.py`, "
             "records resampled with replacement):", "",
             "| sample | n | level / criterion | F1 | 95% CI |", "|---|---|---|---|---|"]
    for path in files:
        d = json.loads(path.read_text(encoding="utf-8"))
        n = d["sample"]["n_records"]
        sample = Path(d["sample"]["path"]).name
        for crit, m in (d.get("pair_level") or {}).items():
            lines.append(f"| {sample} | {n} | pair / {crit} | {_f(m['f1']['point'])} | "
                         f"[{_f(m['f1']['ci_low'])}, {_f(m['f1']['ci_high'])}] |")
        s = d["sentence_level"]["f1"]
        lines.append(f"| {sample} | {n} | sentence | {_f(s['point'])} | [{_f(s['ci_low'])}, {_f(s['ci_high'])}] |")
    return lines + [""]


def attention_section(results: Path) -> list[str]:
    lines = ["## 2. BiLSTM span tagger: with vs without attention", ""]
    data = _load(results, "attention/attention_vs_noattention.json")
    if data is None:
        return lines + [NOT_MEASURED.format("attention/attention_vs_noattention.json"), ""]
    lines += ["| variant | seed | dev F1 | strict F1 | overlap F1 | sentence F1 |", "|---|---|---|---|---|---|"]
    means = {}
    for variant, seeds in data["runs"].items():
        for seed, r in sorted(seeds.items(), key=lambda kv: int(kv[0])):
            lines.append(f"| {variant} | {seed} | {_f(r['dev_f1'])} | {_f(r['strict']['f1'])} | "
                         f"{_f(r['overlap']['f1'])} | {_f(r['sentence_f1'])} |")
        means[variant] = statistics.mean(r["overlap"]["f1"] for r in seeds.values())
    lines += ["", f"Sample: {data['sample']}. Mean overlap F1 over seeds: "
              + ", ".join(f"{k} {_f(v)}" for k, v in means.items()) + ".",
              "dev F1 is on the 25-sentence synthetic dev split used for epoch selection; the other "
              "columns are held-out gold_test. The gap between them is overfitting to template data. "
              "Three seeds per variant is too few to call the attention difference significant.", ""]
    return lines


def classifier_section(results: Path) -> list[str]:
    lines = ["## 3. Sentence-level causal / not-causal classifiers", ""]
    files = sorted((results / "confusion").glob("*.json"))
    if not files:
        return lines + [NOT_MEASURED.format("confusion/*.json"), ""]
    lines += ["| model | sample | n | tp | fp | fn | tn | accuracy | causal F1 | not-causal F1 | macro F1 | 95% CI causal F1 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for path in files:
        d = json.loads(path.read_text(encoding="utf-8"))
        cm, pc = d["confusion_matrix"], d["per_class"]
        sample = "SemEval test" if "semeval" in d["name"] else "synthetic test split"
        boot = _load(results, f"bootstrap_{d['name']}_semeval_test.json")
        ci = (f"[{_f(boot['sentence_level']['f1']['ci_low'])}, {_f(boot['sentence_level']['f1']['ci_high'])}]"
              if boot else "not computed")
        lines.append(f"| {d['name']} | {sample} | {d['n']} | {cm['tp']} | {cm['fp']} | {cm['fn']} | {cm['tn']} | "
                     f"{_f(d['accuracy'])} | {_f(pc['causal']['f1'])} | {_f(pc['not_causal']['f1'])} | "
                     f"{_f(d['macro_f1'])} | {ci} |")
    lines += ["", "Criterion: binary sentence label (causal = the sentence states a cause-effect relation); "
              "per-class F1 and macro average over the two classes. SemEval test (2717 sentences, 328 "
              "causal) is held out; the 27-sentence synthetic split comes from the training distribution. "
              "Accuracy alone is misleading here: the not-causal class dominates.", ""]
    return lines


def rag_section(results: Path) -> list[str]:
    lines = ["## 4. Graph-RAG", ""]
    data = _load(results, "rag_eval.json")
    if data is None:
        return lines + [NOT_MEASURED.format("rag_eval.json") + ". Graph-RAG is not implemented; the "
                        "draft question set `data/test/rag_questions.jsonl` is unverified.", ""]
    return lines + [f"MRR {_f(data.get('mrr'))}, Hit@1 {_f(data.get('hit@1'))}, Hit@3 {_f(data.get('hit@3'))}, "
                    f"sign accuracy {_f(data.get('sign_accuracy'))} (n={data.get('n')}).", ""]


def nli_section(results: Path) -> list[str]:
    lines = ["## 5. NLI verification", ""]
    data = _load(results, "nli_eval.json")
    esnli = _load(results, "esnli.json")
    if data is None:
        lines.append(NOT_MEASURED.format("nli_eval.json") + ". Only the lexical backend `src/nli.py` "
                     "exists, and there is no labeled premise/hypothesis set to score it on.")
    else:
        lines.append(f"Accuracy {_f(data.get('accuracy'))} (n={data.get('n')}), share of answers passing "
                     f"{_f(data.get('pass_rate'))}.")
    lines.append("e-SNLI: " + (f"accuracy {_f(esnli.get('accuracy'))}" if esnli else
                               NOT_MEASURED.format("esnli.json")) + ".")
    return lines + [""]


def latency_section(results: Path) -> list[str]:
    lines = ["## 6. Inference latency (CPU)", ""]
    data = _load(results, "latency.json")
    if data is None:
        return lines + [NOT_MEASURED.format("latency.json"), ""]
    lines += ["| method | median ms | p95 ms | sentences / s |", "|---|---|---|---|"]
    for name, m in data["methods"].items():
        if "error" in m:
            lines.append(f"| {name} | error: {m['error']} | | |")
        else:
            lines.append(f"| {name} | {m['median_ms']:.2f} | {m['p95_ms']:.2f} | "
                         f"{m['throughput_sentences_per_sec']:.1f} |")
    env = data["environment"]
    lines += ["", f"Sample: {data['sample']['n']} sentences cycled from `{data['sample']['path']}`, one warm-up "
              f"call excluded. {env['note']}. Machine: {env['platform']}, Python {env['python']}, "
              f"torch {env['torch']}.", ""]
    return lines


def build(results: Path) -> str:
    lines = ["# Results summary", "",
             "Generated by `python scripts/make_report.py` from `results/*.json`; do not edit by hand. "
             "The per-number passport (sample, criterion, dev/held-out) is `docs/metrics_passport.md`; "
             "concrete failures are in `results/ERRORS.md`.", ""]
    for section in (extraction_section, attention_section, classifier_section, rag_section,
                    nli_section, latency_section):
        lines += section(results)
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--output", default="results/SUMMARY.md")
    args = ap.parse_args(argv)
    out = Path(args.output)
    out.write_text(build(Path(args.results)), encoding="utf-8")
    print(f"Saved {out}")
    return out


if __name__ == "__main__":
    sys.exit(main() and 0)
