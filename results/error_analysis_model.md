# Error analysis: span boundaries, XLM-R + LoRA tagger vs BiLSTM tagger

Written for: the author, to document the boundary-error failure mode referenced in the project
plan. `results/extraction_comparison.json` only has aggregate P/R/F1 per method and sample, not
per-sentence predictions, so the concrete examples below come from the per-example file that
actually has them: `models/xlmr_cause_effect_lora/test_predictions.jsonl` (639 sentences, CNC V2
internal test split, English). This complements `error_analysis_baseline.md` / `error_analysis_v2.md`,
which cover the rule-based extractor's errors on `gold_test.json`.

## Setup

For every sentence where both `gold_tags` and `predicted_tags` contain at least one CAUSE or
EFFECT span, spans are BIO-decoded (`src.model_tagger._spans`, adjacent same-type spans merged)
and compared as surface phrases. 337 of 639 sentences (53%) have at least one mismatched span of
this kind — this is a token-classification model, not a sequence tagger with a transition
constraint, so boundary slips are the dominant error mode, not missed/extra relations.

## Error taxonomy with examples

### 1. Under-extension: predicted span stops short of the gold phrase

> "He said incidents of protest affected voting stations in areas including Mahikeng..."
> gold CAUSE: `incidents of protest` — predicted CAUSE: `incidents`

> "He said some 200 protesters became violent, and traffic had to be diverted."
> gold EFFECT: `traffic had to be diverted` — predicted EFFECT: `had to be diverted`

The model finds the right phrase but tags only its head noun or drops a leading modifier/subject.

### 2. One phrase split into two spans (repeated `B-` instead of `I-`)

> "In 2009, riots broke out in the capital, Urumqui, and in their wake, mass arrests were made and
> many Uyghurs were imprisoned..."
> gold EFFECT: `mass arrests were made and many Uyghurs were imprisoned or "disappeared"` —
> predicted EFFECT: two separate spans, `mass arrests were made and` / `many Uyghurs were
> imprisoned or "disappeared"`.

> "The clashes left at least six students and a security guard injured."
> gold EFFECT: `left at least six students and a security guard injured` — predicted EFFECT: `left`
> / `at least six students and a security guard injured` as two spans.

This is the failure mode `src.model_tagger._spans` already has a documented heuristic merge step
for (see its docstring); these two sentences are exactly the pattern it targets, and after the
heuristic merge they still end up as two spans here because the repeated `B-` is not adjacent
(there is an intervening `O` or boundary token), which the merge only fixes for directly adjacent
spans.

### 3. Cause/effect swapped on the same clause

> "The LMC workers later protested by dumping garbage on the Hardoi road and blocking traffic."
> gold: CAUSE `The LMC workers later protested`, EFFECT `dumping garbage on the Hardoi road and
> blocking traffic` — predicted: CAUSE and EFFECT spans swapped (predicted CAUSE =
> gold's EFFECT phrase, predicted EFFECT = gold's CAUSE phrase).

The model finds the two correct phrases but assigns them the wrong role; a plain span-overlap
metric alone would miss this, since both predicted phrases match a gold phrase under the overlap
criterion — it is caught only because `evaluate_extraction`'s pair matching requires cause and
effect to match on their own sides, not just as an unordered pair.

## Comparison with the rule-based extractor's errors

The rule-based extractor's dominant error type on `gold_test.json` is a **missed marker** (verb or
connective not in the pattern list — see `error_analysis_v2.md`), i.e. it mostly fails by saying
nothing. The LoRA/BiLSTM taggers' dominant error type here is the opposite: they usually find a
causal span but get its exact boundary, split, or role wrong. This matches the two extractors'
P/R/F1 shape in `results/extraction_comparison.json` (rules has lower recall but boundary-exact
precision when it fires; the tagger-based `model` method has both lower precision and recall under
the strict criterion, but its overlap-criterion numbers degrade less, consistent with "right
general area, wrong exact edges").
