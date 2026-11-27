# Error analysis: rules on gold_test (overlap criterion)

Written for: the author, to plan the next extraction step. Analysis only; no code was changed.

## Setup

- Predictions: `extract_triples(parse(text), "rules")` for each of the 90 sentences in `data/processed/gold_test.json` (56 causal sentences, 56 gold pairs, all `lang = en`).
- Matching: `overlap` criterion from `eval/evaluate_extraction.py` (shared tokens / longer phrase >= 0.5 on both cause and effect), one-to-one per sentence. This reproduces the baseline counts: **tp 25, fp 17, fn 31**.
- Each unmatched item was given one type, in this order:
  1. `normalization`: the two phrases are equal after spaCy lemmatization and removing spaces, or the only difference is a lemma error (e.g. `dos` for `doses`).
  2. `wrong_boundaries`: the right pair was produced with partial overlap (same direction, extra or missing words, or a paraphrase on one side).
  3. `missed_marker`: no predicted pair touches the gold cause or effect; the causal marker that the rules do not cover is named.
  4. `false_positive`: a predicted pair with no gold counterpart in the sentence.
- Classification was automatic for matching and then reviewed by hand. The labels are my judgement, not an independent annotation.

## Error counts

Items are the 48 unmatched sides (31 FN + 17 FP). A wrong-span error shows up as one FN and one FP, so the unique error events are fewer.

| Type | FN items | FP items | Items total | Unique events |
|---|---|---|---|---|
| missed_marker | 23 | 0 | 23 | 23 |
| wrong_boundaries | 6 | 7 | 13 | 6 |
| normalization | 2 | 2 | 4 | 2 |
| false_positive | 0 | 8 | 8 | 8 |
| **Total** | **31** | **17** | **48** | **39** |

Note: `r55` has two FP items for one FN (both are wrong_boundaries), so it counts as one event.

## Examples (2-3 per type)

### missed_marker
- `Poor sleep contributes to a weakened immune system.`: gold `poor sleep -> weakened immune system`; no pair predicted. Marker not covered: `contributes to`.
- `The infection gives rise to severe pneumonia in older patients.`: gold `infection -> severe pneumonia`; no pair. Marker not covered: `gives rise to`.
- `Lower taxes encourage businesses to invest more.`: gold `lower tax -> business investment`; no pair. Marker not covered: `encourage`.

### wrong_boundaries
- `Lung cancer is caused by long-term exposure to asbestos.`: predicted cause `long term exposure to asbestos` (5 tokens) vs gold `asbestos exposure` (2 tokens); shared 2 / 5 = 0.40 < 0.5. Extra words `long term`, `to`.
- `The central bank raised rates because inflation was too high.`: predicted cause `inflation be too high` passes (2/4 = 0.50), but effect `central bank raise rate` vs gold `rate hike` gets 1/4 = 0.25. The extra subject and verb, plus the paraphrase `raise` / `hike`, cause the failure.
- `Failed harvests in 1315 hence caused widespread hunger.`: predicted `fail harvest in 1315 -> cause widespread hunger` (and `-> widespread hunger`). The cause keeps `in 1315` and the lemma `fail`; the effect keeps the verb `cause` after the forward marker `hence`.

### normalization
- `Missed doses led to a relapse of the disease.`: predicted cause `miss dos` (spaCy lemma error: `doses` -> `dos`), gold `missed dose`. The mismatch comes from lemmatization, not from the causal relation, which is found.
- `A memory leak caused the application to slow down.`: predicted effect `application slow down`, gold `application slowdown`. The only difference is the compound spelling (space vs no space).

### false_positive
- `The plant generates electricity from solar panels.`: predicted `plant -> electricity`. `generate` is in `CAUSE_VERBS` but this sentence is not causal.
- `The debate was about what causes inflation, but no consensus emerged.`: predicted `what -> inflation`. The wh-word is taken as the cause.
- `Stress triggers migraines in many patients.`: predicted `stress -> many patient`. The prepositional phrase `in many patients` is attached as an effect. The correct pair `stress -> migraine` is found separately.
- `Industrial waste causes pollution in rivers.`: predicted `industrial waste -> river`. Same cause: `in rivers` becomes an effect.

## Missed markers, sorted by frequency

Each entry is one missed event (23 in total). Sorted by number of events, then alphabetically.

| # | Marker (as in text) | Events | Example sentence IDs (gold_test index) | Notes |
|---|---|---|---|---|
| 1 | contribute to / contributes to / contributed to | 4 | 2, 20, 36, 49 | verb `contribute` not in `CAUSE_VERBS` |
| 2 | give rise to / gives rise to / gave rise to | 3 | 3, 23, 54 | multi-word connective, not supported |
| 3 | thanks to | 2 | 4, 17 | fronted (17) and mid-sentence (4); `thanks to` not a connective; reversed direction in 4 |
| 4 | allowing | 1 | 52 | parsed as `advcl` with no subject; rules need a cause subject |
| 5 | as a result of | 1 | 18 | only `result from` is handled |
| 6 | brought about | 1 | 41 | `bring` is in `CAUSE_VERBS`, but the particle `about` form is not matched |
| 7 | can damage | 1 | 39 | verb `damage` not in `CAUSE_VERBS` |
| 8 | cause of (noun) | 1 | 0 | noun `cause` as attribute of `is`; only a root noun subject is handled |
| 9 | responsible for | 1 | 12 | not a connective |
| 10 | destroyed | 1 | 42 | verb `destroy` not in `CAUSE_VERBS` |
| 11 | encourage | 1 | 24 | verb not in `CAUSE_VERBS` |
| 12 | forced ... to | 1 | 11 | verb `force` not in `CAUSE_VERBS` |
| 13 | leading to (participial) | 1 | 22 | `advcl` participle after a comma; rules did not fire |
| 14 | push up | 1 | 15 | phrasal verb `push` not in `CAUSE_VERBS` |
| 15 | raises | 1 | 10 | verb `raise` not in `CAUSE_VERBS` |
| 16 | results in | 1 | 33 | parser error: `Overfishing` tagged VERB ROOT, `results` tagged NOUN dobj |
| 17 | which slowed | 1 | 21 | verb `slow` not in `CAUSE_VERBS`; relative clause |

Summary: 12 of the 23 misses come from verbs or phrasal verbs that are not in `CAUSE_VERBS` (`contribute` x4, `raise`, `force`, `push up`, `slow`, `encourage`, `damage`, `destroy`, `bring about`). 8 come from connective phrases that are not in the marker lists (`gives rise to` x3, `thanks to` x2, `as a result of`, `responsible for`, `cause of`). 3 come from parse structure the rules do not follow (`results in` in 33 is a parser error; participial `leading to` in 22 and `allowing` in 52 are `advcl` clauses without a cause subject).

## Other observations

- **Extra prepositional effects.** Three false positives (`in rivers`, `in the 1970s`, `in many patients`) come from `in`-phrases that the rules add as effects. The `in 1315` attached to a cause is a wrong-boundaries case. A simple check could filter time and place phrases.
- **Verb polysemy.** `generate`, `produce` and `create` are in `CAUSE_VERBS`, but in these sentences they only mean production. Three false positives (`plant`, `bakery`, `company`/`artist`) come from this.
- **Gold labels.** No gold label looked wrong during this review. Record 86 has an empty gold set, and the prediction `what -> inflation` is a rule error. Record 6 has a valid gold pair that the rules find; the extra pair is the error.
- **Recall is the main gap.** 23 of the 39 unique events are missed markers. The rule lists miss almost every verb in the gold set that is not a classic cause verb.
- **Overlap is lenient on short phrases.** A single shared word between two 2-token phrases is enough (1/2 = 0.5). That is how `r13` (`lack of iron` / `iron deficiency`) is almost accepted and why paraphrases fail only on the other side.

## Caveats

- Each item has one primary type. Some items could be read as two types (e.g. `r8`: lemma `skip` plus extra `patient`); the label follows the largest cause of the failure.
- `results in` (r33) is labelled missed_marker because no pair was produced; the cause is a parser error, which was checked by reading the parse of that sentence only.
- This analysis covers only the 90-sentence `gold_test.json`, which was drafted with an LLM and not verified by a second annotator. The gold file was not used to tune the rules.
