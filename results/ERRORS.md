# Five real system errors, one per component

Each case was reproduced with the current code (rules extractor, default settings); the commands
are in the "Reproduce" lines. Graph-RAG is not implemented, so it has no entry. Broader error
statistics are in `results/error_analysis_v2.md` (rules on `gold_test.json`) and
`results/error_analysis_model.md` (span taggers).

## 1. Extraction: implicit causality on the held-out set is not extracted at all

- **Input** (`data/test/en_test.jsonl`): "With the topsoil powder-dry, young maize roots could not take
  up enough moisture." / "A hot wind then stripped the remaining water from exposed fields." /
  "Growers say the stress may have cut the expected harvest by a third."
- **Got:** no relation for any of them.
- **Expected:** `the topsoil powder-dry -> young maize roots could not take up enough moisture`,
  `A hot wind -> the remaining water from exposed fields`, `the stress -> the expected harvest`.
- **Cause:** the rules fire only on an explicit marker (`cause`, `lead to`, `because of`, ...).
  en_test is narrative text where causality is carried by an absolute clause ("With X, Y"), by a
  lexical verb with its own meaning ("stripped", "cut"), or by a conditional. `cut` is deliberately
  not extracted (see CLAUDE.md "Known limitations"). This is why pair-level recall on en_test is
  0.02 (overlap) against 0.61 on gold_test, whose sentences were written around explicit markers.
- **Fix later:** a trained extractor on real causal text (CNC V2 is the closest available corpus);
  adding more marker rules would only move the problem, and tuning rules on en_test would destroy it
  as a held-out set.
- **Reproduce:** `python -m eval.evaluate_extraction --method rules --data data/test/en_test.jsonl`

## 2. Entity matching: question words that do not share a token with any node

- **Input:** text "Drought reduces crop yields. Crop failure raises food prices.", question "How does
  drought affect food prices?". Russian: text "Засуха привела к неурожаю.", question "Как засуха
  влияет на урожай?".
- **Got:** "Entities from the question were not found in the graph." for both.
- **Expected:** for English, an honest "no chain" is right (see below); for Russian, the chain
  `засуха -> неурожай`.
- **Cause:** English: the graph has a single edge `drought -> crop yield` (polarity -1). "raises" is
  not an extracted verb, so "food price" is not a node; and even if it were, "crop yield" and
  "crop failure" are different nodes. Russian: the question entity is `урожай`, the node is
  `неурожай`; `find_node` matches exact strings or token subsets, and these are different tokens.
  Entity resolution with embeddings is applied between graph nodes, not between question phrases
  and nodes.
- **Fix later:** match question phrases to nodes by embedding similarity (top-k candidates, the
  Graph-RAG step 1 in the plan), and keep the direction guard so `урожай` maps to `неурожай` with a
  flipped sign instead of as a synonym.
- **Reproduce:** `python -m src.pipeline --lang ru --text "Засуха привела к неурожаю." --question "Как засуха влияет на урожай?"`

## 3. Polarity: a decrease cue in a middle node was counted twice (fixed)

- **Input:** "Drought leads to crop failure. Crop failure causes prices to rise." + "How does
  drought affect prices?" (and the Russian equivalent).
- **Got (before the fix):** sign `-`, i.e. "drought lowers prices".
- **Expected:** sign `+`: drought raises prices.
- **Cause:** an edge's polarity is relative to the base quantity of its effect ("causes crop
  failure" is -1: the crop goes down), while the next edge treats the node as named ("crop failure
  raises prices" is +1 for more crop failure). Multiplying the two raw polarities counted "failure"
  twice. Two existing tests had pinned the wrong sign.
- **Fix (done, commit f846493):** the chain sign also multiplies in the decrease cues of every
  intermediate node's name; single edges are unchanged; three scenario tests cover it.
- **Remaining risk:** node names are lemma strings, so a merged node whose canonical label lost the
  cue word (e.g. "failure of the crop" merged into "harvest") would be signed wrongly.

## 4. Sentence classifier: the synthetic-trained MLP calls everything causal

- **Input:** the 27-sentence synthetic test split (21 causal, 6 non-causal) and `gold.json`.
- **Got:** tp 21, fp 6, fn 0, tn 0 on the split — every sentence labeled causal; recall 1.00 at
  precision 0.87 on `gold.json`.
- **Expected:** at least some of the 6 non-causal sentences labeled not causal.
- **Cause:** 240 causal vs 60 non-causal training sentences without class weighting, and a mean of
  word embeddings that ignores word order, so the decision collapses to the majority class. The
  headline accuracy 0.78 hides this; the not-causal F1 of 0.00 shows it. The SemEval-trained
  checkpoint (class-weighted, pos_weight ~7) does not have this failure (not-causal F1 0.97).
- **Fix later:** class weighting as in the SemEval training path, report per-class F1 by default.
- **Reproduce:** `python scripts/plot_training_curves.py`, then `results/confusion/mlp_synthetic.json`

## 5. Lexical NLI: accepts an unsupported claim, rejects a supported one

- **Input and output** (`src.nli.verify` / `verify_chain`):
  - claim "drought directly causes floods.", evidence "Drought causes crop failure, and floods
    destroy roads." → **entailment** (score 0.75). Expected: neutral — the evidence never links
    drought to floods.
  - claim "drought directly causes crop failure.", evidence "Drought leads to crop failure, not to
    floods." → **contradiction**. Expected: entailment — the negation is about floods.
  - Russian chain `засуха -> неурожай` against "Засуха привела к неурожаю." → **neutral** (score
    0.25). Expected: entailment.
- **Cause:** the backend is a bag of content words plus "is there a negation word anywhere". It
  sees no structure (who causes what), no negation scope, no inflection ("неурожай" vs "неурожаю"),
  and the claim is rendered with English template words ("directly causes") even for Russian.
- **Fix later:** a trained multilingual NLI model with one premise/hypothesis pair per edge (needs a
  one-time weight download, an open decision); until then the lexical check must not be presented
  as verification. The first case is the dangerous one: it would let a wrong answer through.
- **Reproduce:** `python -c "from src.nli import verify; print(verify('drought directly causes floods.', ['Drought causes crop failure, and floods destroy roads.']))"`

## Also found while writing the end-to-end tests

`--extractor hybrid` crashed with `FileNotFoundError` when `models/tagger.pt` was missing, even for
text the rules fully covered. It now warns and falls back to rules (commit 5453dbc); explicit
`--extractor tagger` still raises, because the user asked for the model.
