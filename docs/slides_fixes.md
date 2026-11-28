# Slide corrections and future-work list

For the team and the instructor checking the slides against what is actually implemented. Every
number here is copied from `docs/metrics_passport.md`; check it there before reusing one.

## What to fix on the slides

| Slide | Currently says | What is true | Fix |
|---|---|---|---|
| 1 | "derives implicit conclusions by deduction" | Conclusions are paths over explicit extracted links, combined with a sign and a heuristic confidence (`src/inference.py`); there is no logic-rule engine | "builds signed chains from explicit causal statements" |
| 2 | Datasets: e-SNLI/MNLI, EventStoryLine/Causal Corpora | Template synthetic data (tagger, synthetic MLP), SemEval-2010 Task 8 (sentence classifiers), CNC V2 + SemEval train spans (XLM-R+LoRA). No NLI data was used | Move e-SNLI/MNLI and EventStoryLine to future work; name the real sources |
| 2 | Key metrics: NLI accuracy, MRR/Hit@K, BLEU/Perplexity | Not computed | Keep only P/R/F1 (with bootstrap CIs) and the per-class confusion matrices |
| 3 | "Knowledge graph: a vectorized graph"; "Symbolic logic engine: deduction algorithm" | A NetworkX graph of lemma-string nodes; path search plus sign/confidence combination | "NetworkX graph" and "chain search with polarity" |
| 3 | "Text synthesis: Chain-of-Thought" | Template answers | Say that answers are template-based |
| 4 | TransE, LoRA, Graph-RAG, Seq2Seq, cross-lingual RU/KZ, multi-head attention | Implemented: multi-head attention (BiLSTM tagger), an experimental XLM-R+LoRA tagger, Russian marker rules. Not implemented: TransE, Graph-RAG, Seq2Seq, Kazakh | Keep attention, LoRA (experimental) and Russian rules; move the rest to future work |
| 5 | "Drought indirectly causes prices to rise" as a model inference | A path over two explicit links found by path search | Explain: "derived from the chain of extracted statements" |
| 5 | "Takeaway: genuine multi-step reasoning" | Chains of up to 4 explicit links | Soften the wording |

## Ready text for slides 2-4

**Slide 2. Data and metrics**
- SemEval-2010 Task 8, binary (Cause-Effect vs other): train 8000, test 2717. Trains and tests the sentence classifiers.
- `gold.json`: 30 sentences, a development fixture (the rules were written against it).
- `gold_test.json`: 90 sentences, 37.8% without a causal relation. Dev set: its error analysis shaped the rule extension. Labels drafted with an LLM assistant, not verified by a second annotator.
- `data/test/en_test.jsonl` (87) and `ru_test.jsonl` (64): held out, never used to write or tune a rule.
- Metrics: precision, recall, F1 (micro). Sentence level for classifiers; cause/effect pair matching (strict and overlap criteria) for extractors.

**Slide 3. What is implemented**
- spaCy dependency rules extract cause -> effect pairs (English); marker rules for Russian.
- Edges carry polarity, negation and hedging; NetworkX graph; signed, confidence-weighted chain search between the question's entities.
- BiLSTM span tagger with its own multi-head self-attention (trained on template data); experimental XLM-R + LoRA tagger.
- MLP and BiLSTM sentence classifiers (SemEval): detect whether a sentence is causal.
- Template answer citing the supporting source sentences; offline lexical overlap check (not an NLI model).

**Slide 4. Results** (sentence level unless stated)

| Set | Method | P | R | F1 |
|---|---|---|---|---|
| SemEval test (2717, held out) | rules | 0.647 | 0.503 | 0.566 |
| SemEval test (2717, held out) | MLP | 0.765 | 0.716 | 0.740 |
| SemEval test (2717, held out) | BiLSTM | 0.667 | 0.829 | 0.739 |
| gold_test (90, dev for the rules) | rules | 0.977 | 0.750 | 0.848 |
| gold_test (90) | MLP | 0.885 | 0.411 | 0.561 |
| gold_test (90) | BiLSTM | 0.826 | 0.339 | 0.481 |
| en_test (87, held out), pair level, overlap | rules | 0.200 | 0.019 | 0.035 |

Notes: on `gold.json` (30) the rules score F1 1.0, but they were developed on that file. The
classifiers do not identify cause and effect. The en_test row is the honest held-out extraction
result and should be shown next to the gold_test row.

Source of the numbers: `python -m src.evaluate --semeval`, `python -m src.evaluate --gold-test`,
`python -m eval.evaluate_extraction --method rules --data data/test/en_test.jsonl` (outputs kept in
`results/cli_evaluate_output.txt` and `results/SUMMARY.md`).

## Future work (not implemented)

- TransE graph embeddings of entities.
- Seq2Seq / T5 answer generation.
- Graph-RAG retrieval and MRR / Hit@K for chain retrieval (a draft, unverified question set exists: `data/test/rag_questions.jsonl`).
- Kazakh (zero-shot experiment only); a Russian tagger, hybrid mode and answer templates.
- Training on EventStoryLine and Causal-TimeBank (needs local files and a license check).
- Training on e-SNLI and MNLI; a model-based NLI check with an accuracy number.
- Real LLM-generated synthetic data (the generator exists, but its batches were not valid; see REPORT).
- BLEU / ROUGE / perplexity for answers.
