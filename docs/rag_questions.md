# Dataset card: `data/test/rag_questions.jsonl`

**Status: unverified draft (`"verified": false` on every row). Do not report a Graph-RAG number on
this set until a person has checked each row.** The questions and gold chains were drafted with an
LLM assistant.

## Purpose

Evaluation set for a future Graph-RAG step (question -> entity matching -> chain search -> answer).
Graph-RAG itself is not implemented yet.

## How the gold chains were built

From the **gold annotations and the text** of `data/test/en_test.jsonl` and
`data/test/ru_test.jsonl`, **not** from the graph the system builds. A gold chain built from the
system's own graph would only measure whether the system agrees with itself; on en_test that graph is
almost empty anyway (rules recall 0.02, see `results/SUMMARY.md`).

A multi-hop chain joins two annotated relations of the same document when the text makes one
relation's effect the next one's cause, usually through coreference ("A late frost damaged
blossoms. **The damaged flowers** set fewer apples."). The `notes` field names the coreference that a
link relies on.

## Fields

| field | meaning |
|---|---|
| `id`, `question`, `lang` | `rag_01`...; the question wording is natural and does not copy node names |
| `doc_id` | the source document; `null` for cross-document questions |
| `source_entity`, `target_entity` | the question's two concepts, as short phrases |
| `gold_chain` | concept phrases from source to target; `null` = no answer in the text |
| `gold_polarity` | `+` / `-`: the direction of change of the **target as named** in the chain (e.g. `"apples"`, `-` = fewer apples). `null` when there is no answer |
| `hops` | `len(gold_chain) - 1`, or `null` |
| `hedged` | at least one link is stated with *may / could / might / can* |
| `implicit_links` | links the text implies but does not state with a causal marker; a reviewer should accept or drop each one |
| `verified` | `false` until checked by a person |

Chain nodes are concept phrases, not system node strings: an evaluation must match them to graph
nodes through entity resolution, and should state that matching rule next to its number.

## Composition (36 questions)

| | English | Russian | total |
|---|---|---|---|
| 1 hop | 11 | 4 | 15 (42%) |
| 2 hops | 8 | 4 | 12 (33%) |
| 3 hops | 3 | 1 | 4 (11%) |
| no answer | 3 | 2 | 5 (14%) |

The plan asked for about 20% three-hop questions. The texts do not support that: every three-hop
chain here needs one implicit link (`implicit_links`), so there are only 4 rather than padding the set
with weaker chains. Three of the five "no answer" questions (two English, one Russian) are about a
relation the text explicitly **denies** ("the bottleneck has not yet caused a shortage of flour"); the expected answer
is "no link", with the denial as counter-evidence. The others pair concepts from different documents.

## What a reviewer should check

1. Each gold chain follows from the text, and each coreference in `notes` is right.
2. Each entry in `implicit_links`: keep it (the chain stays) or reject it (set the chain to `null`
   or shorten it).
3. `gold_polarity` matches the definition above.
4. Then set `"verified": true` on the rows that were checked.
