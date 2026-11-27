"""Build a template-based synthetic dataset without any API calls.

Writes data/processed/synthetic.jsonl with 300 sentences (240 causal, 60 non-causal),
each marked "source": "template". Deterministic (seed 17).
Causal rows use the same schema as generate_data.py: text, cause, effect, trigger.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "synthetic.jsonl"
SEED = 17
N_CAUSAL, N_NEG = 240, 60

# (cause, effect) noun phrases; each pair is used with every template.
PAIRS = [
    ("drought", "crop failure"), ("heavy rain", "flooding"), ("a heat wave", "water shortages"),
    ("the frost", "fruit losses"), ("a storm", "power outages"), ("low rainfall", "food shortages"),
    ("the crop failure", "higher food prices"), ("rising fuel costs", "higher transport prices"),
    ("a tax increase", "lower sales"), ("the interest rate hike", "slower housing demand"),
    ("poor sleep", "reduced concentration"), ("a virus outbreak", "hospital overload"),
    ("air pollution", "respiratory illness"), ("heavy traffic", "longer commute times"),
    ("a bug in the code", "system crashes"), ("a missing index", "slow queries"),
    ("overfishing", "fish stock decline"), ("deforestation", "soil erosion"),
    ("a chemical reaction", "a change in color"), ("high pressure", "a rise in temperature"),
    ("budget cuts", "fewer teachers"), ("a long strike", "delayed deliveries"),
    ("a sudden market crash", "panic selling"), ("cheap credit", "a housing boom"),
    ("a broken pump", "a flooded basement"), ("excess fertilizer", "algae blooms"),
    ("a lack of exercise", "weight gain"), ("urban sprawl", "more car use"),
    ("a late harvest", "lower grain quality"), ("a strong wind", "a wildfire spread"),
    ("the new policy", "a drop in enrollment"), ("a shortage of drivers", "late bus arrivals"),
    ("a viral post", "a surge in visitors"), ("the drought", "a fall in river levels"),
    ("the heat", "increased energy use"), ("late payments", "a credit score drop"),
]

# (template, trigger) — the cause and effect are inserted verbatim.
CAUSAL_TEMPLATES = [
    ("{C} causes {E}.", "causes"),
    ("{C} leads to {E}.", "leads to"),
    ("{C} results in {E}.", "results in"),
    ("{E} because of {C}.", "because of"),
    ("{C}, therefore {E}.", "therefore"),
    ("Because of {C}, {E}.", "because of"),
    ("{C} produces {E}.", "produces"),
]

NEG_TEMPLATES = [
    "{A} was reported after {B} in the same week.",
    "{A} and {B} were both discussed in the meeting.",
    "Analysts recorded {A} while {B} was also measured.",
    "{A} happened before {B} was announced.",
    "The report describes {A} and, separately, {B}.",
]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def build(seed: int = SEED):
    rng = random.Random(seed)
    rows, seen = [], set()

    causal = []
    for c, e in PAIRS:
        for tpl, trig in CAUSAL_TEMPLATES:
            causal.append((tpl.format(C=c, E=e), c, e, trig))
    rng.shuffle(causal)
    for text, c, e, trig in causal:
        sent = _cap(text)
        if sent.lower() in seen:
            continue
        seen.add(sent.lower())
        # The cause/effect strings are lowercase in PAIRS; match the sentence case-insensitively.
        rows.append({"text": sent, "cause": c, "effect": e, "trigger": trig, "source": "template"})
        if sum(1 for r in rows if r["cause"] is not None) == N_CAUSAL:
            break

    negs = []
    nouns = sorted({x for pair in PAIRS for x in pair})
    for tpl in NEG_TEMPLATES:
        for a in nouns:
            for b in nouns:
                if a != b:
                    negs.append(tpl.format(A=a, B=b))
    rng.shuffle(negs)
    n_neg = 0
    for text in negs:
        sent = _cap(text)
        if sent.lower() in seen:
            continue
        seen.add(sent.lower())
        rows.append({"text": sent, "cause": None, "effect": None, "trigger": None, "source": "template"})
        n_neg += 1
        if n_neg == N_NEG:
            break
    rng.shuffle(rows)
    return rows


def main() -> int:
    rows = build()
    n_pos = sum(1 for r in rows if r["cause"] is not None)
    if n_pos != N_CAUSAL or len(rows) - n_pos != N_NEG:
        print(f"Warning: got {n_pos} causal and {len(rows) - n_pos} negative rows", file=sys.stderr)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows ({n_pos} causal, {len(rows) - n_pos} negative) to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
