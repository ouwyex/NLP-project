# Error analysis: rules v2 on gold_test (overlap criterion)

Written for: the author, to plan the next extraction step. Analysis only; the taxonomy and counting
rules are the same as in `error_analysis_baseline.md`, so the two files are directly comparable.

## Setup

- Predictions: `extract_relations_full(parse(text), "rules")` (denied relations dropped, as in evaluation) on the 90 sentences of `data/processed/gold_test.json` (56 causal, 56 gold pairs, all `en`).
- Matching: overlap criterion, one-to-one per sentence. Counts: **tp 34, fp 10, fn 22**
  (baseline: tp 25, fp 17, fn 31).
- Caveat: `gold_test` was the error-analysis set for both the v1 extension and the v2 changes. The v2 numbers are therefore optimistic, not held-out estimates. The independent check is the SemEval run in the section below.

## What changed from baseline (and from v1)

Changes made in v2, each driven by an error on `gold_test`:

1. `in` is no longer an effect preposition for generic verbs. Only `result in` keeps it. This removed the false pairs `stress -> many patient`, `industrial waste -> river`, `oil embargo -> 1970`.
2. A wh-word subject is not a cause: `what causes inflation` produces nothing. This removed `what -> inflation`.
3. `create` and `generate` were removed from the cause verbs. Their only uses in this set are non-causal ("the company created a new logo", "the plant generates electricity"). This removed three false pairs. `produce` was kept; its one remaining false pair (`bakery -> fresh bread`) is listed below.

## Error counts

Items are the unmatched sides: 22 FN + 10 FP = 32. A wrong-span error shows as one FN and one or two FP, so unique events are fewer.

| Type | FN items | FP items | Items total | Unique events |
|---|---|---|---|---|
| missed_marker | 14 | 0 | 14 | 14 |
| wrong_boundaries | 7 | 8 | 15 | 7 |
| normalization | 1 | 1 | 2 | 1 |
| false_positive | 0 | 1 | 1 | 1 |
| **Total** | **22** | **10** | **32** | **23** |

Compared with baseline (48 items, 39 unique events), missed markers are unchanged in kind but the false positives dropped from 17 to 10, and no new error type appeared.

## Examples (2-3 per type)

### missed_marker
- `Overheating can damage the battery.`: gold `overheating -> battery damage`; verb `damage` is not a cause verb.
- `Heavy traffic brought about delays in the network.`: phrasal `bring about` is not matched (`bring` alone is in the list).
- `The treaty ended the war, allowing trade to recover.`: `allowing` is an `advcl` without a cause subject.

### wrong_boundaries
- `Lung cancer is caused by long-term exposure to asbestos.`: predicted `long term exposure to asbestos` vs gold `asbestos exposure`; overlap 2/5 < 0.5.
- `A memory leak caused the application to slow down.`: predicted effect `application slow down`, gold `application slowdown`; the split compound fails the overlap test.
- `Failed harvests in 1315 hence caused widespread hunger.`: predicted cause keeps `in 1315`, and the effect keeps the verb `cause`.

### normalization
- `Missed doses led to a relapse of the disease.`: predicted cause `miss dos` (spaCy lemma error for `doses`), gold `missed dose`.

### false_positive
- `The bakery produces fresh bread every morning.`: `produce` in a production sense; the only remaining non-causal false pair.

## Missed markers, sorted by frequency

All 14 missed events have a distinct cause. The table is by marker; no marker occurs more than once in the remaining set.

| # | Marker (as in text) | Events | Sentence IDs | Notes |
|---|---|---|---|---|
| 1 | cause of (noun, `major cause of`) | 1 | 0 | noun `cause` as attribute of `is` |
| 2 | thanks to (mid-sentence, `was thanks to`) | 1 | 4 | only fronted `thanks to` is supported |
| 3 | raises | 1 | 10 | verb `raise` not in cause verbs (deliberately, see v1 notes) |
| 4 | forced ... to | 1 | 11 | verb `force` not in cause verbs |
| 5 | responsible for | 1 | 12 | not a connective |
| 6 | push up | 1 | 15 | phrasal verb `push` not in cause verbs |
| 7 | which slowed | 1 | 21 | verb `slow` not in cause verbs; relative clause |
| 8 | leading to (participial) | 1 | 22 | `advcl` participle after a comma |
| 9 | encourage | 1 | 24 | verb not in cause verbs |
| 10 | results in | 1 | 33 | parser error: `Overfishing` tagged VERB ROOT, `results` tagged NOUN dobj |
| 11 | can damage | 1 | 39 | verb `damage` not in cause verbs |
| 12 | brought about | 1 | 41 | phrasal form |
| 13 | destroyed | 1 | 42 | verb `destroy` not in cause verbs |
| 14 | allowing | 1 | 52 | `advcl` without a cause subject |

Summary: 9 of the 14 are verbs or phrasal verbs outside the cause-verb list (`raise`, `force`, `push up`, `slow`, `encourage`, `damage`, `bring about`, `destroy`, `allow`). Four are connectives or structures the rules do not cover (`cause of`, mid-sentence `thanks to`, `responsible for`, participial `leading to`). One is a parser error (`results in`). The verbs were left out on purpose in v1 and v2: adding them without a semantic check would reintroduce false pairs like `raise a child`.

## Recall: what did and did not move

- Overlap recall was 0.446 at baseline, 0.607 after the v1 extension, and 0.607 after v2. The v2 changes removed false positives only; they did not add true pairs.
- The remaining recall gap is the 14 missed markers above, plus the 7 wrong-boundary FN items. Missed markers account for 14 of 22 FN items.
- Closing the marker gap needs a semantic filter for the ambiguous verbs (`raise`, `damage`, `slow`), not more string patterns.

## Caveats

- Same as the baseline analysis: one primary type per item, and the classification is a manual review of an automatic first pass.
- `gold_test` labels were drafted with an LLM and not verified by a second annotator.
- The v2 changes were chosen by looking at `gold_test` errors, so the gold_test precision gain is optimistic. The SemEval check below is the less biased number, and it shows a trade-off.

## Independent check: SemEval-2010 Task 8 test (2717 sentences)

Sentence-level, the sentence counts as causal if rules produce at least one pair. Not used for rule development.

| Rules | P | R | F1 | tp / fp / fn |
|---|---|---|---|---|
| v1 (after extension) | 0.623 | 0.524 | 0.570 | 172 / 104 / 156 |
| v2 (after A and B) | 0.647 | 0.503 | 0.566 | 165 / 90 / 163 |

On SemEval v2 trades 7 true positives for 14 fewer false positives. Precision rises, recall falls, and F1 is essentially flat (-0.004).
