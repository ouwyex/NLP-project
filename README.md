# Text-to-Logic Causal Engine

A hybrid NLP prototype (hand-written rules plus small trained PyTorch models) that extracts explicit cause-and-effect statements from text and answers a question with a short chain of statements and their source sentences.

The system has three interchangeable extraction modes: `rules` (hand-written spaCy rules, the baseline), `model` or `tagger` (a BiLSTM with our own multi-head self-attention, trained in PyTorch to tag cause and effect spans), and `hybrid` (rules first, with the model as fallback for sentences the rules miss). spaCy handles linguistic parsing, NetworkX handles graph search, and answers are rendered from templates. The span tagger (a BiLSTM) is trained on synthetic sentences built from templates (`scripts/make_template_data.py`). Two sentence-level classifiers with learned embeddings, an MLP and a BiLSTM, are trained on the public SemEval-2010 Task 8 data (binary: Cause-Effect or not, `scripts/load_semeval.py`). They answer "does this sentence state a causal relation?" and do not produce cause/effect pairs, so they do not feed the graph. An LLM-based generator (`scripts/generate_data.py`) exists but has not produced valid data yet. No API is used at inference time.

## How it works

1. spaCy splits the input into sentences and analyzes their words and grammatical dependencies.
2. Extraction rules look for supported causal verbs (such as *cause*, *lead*, and *result*) and connectives (such as *because of* and *therefore*). Each extracted relation is represented as `cause -> effect` and keeps its source sentence.
3. The relations become directed edges in a graph. If a question mentions two graph entities, the system looks for paths from the first to the second.
4. The answer generator describes the shortest path and prints the sentences that support its edges.

For example, the statements “Drought leads to crop failure” and “Crop failure causes prices to rise” form the chain `drought -> crop failure -> price rise`.

## Requirements and setup

- Python 3.10 or newer
- spaCy 3.7 or newer
- NetworkX 3.0 or newer
- PyTorch 2.0 or newer (CPU is enough)
- HuggingFace `datasets` 2.14 or newer (only for downloading SemEval)
- The spaCy English model `en_core_web_sm` (or another compatible English model)

In PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The default parser is `en_core_web_sm`. To use a different installed spaCy model, set `CAUSAL_ENGINE_SPACY_MODEL` to its name.

## Run the demo

```powershell
python -m src.pipeline
```

Provide your own text and question:

```powershell
python -m src.pipeline --text "Drought leads to crop failure. Crop failure causes prices to rise." --question "How does drought affect prices?"
```

The program first prints the extracted relations, then gives an answer based on the shortest path it finds and lists its evidence sentences. If it cannot resolve the question entities or find a path, it reports that instead.

## Train the neural extractor

Training runs on CPU in a few seconds on the template data. No API key is needed.

```powershell
python scripts\make_template_data.py                                  # 300 template sentences (240 causal, 60 not)
python -m src.train_tagger --epochs 5                                 # models\tagger.pt
python -m src.classifier --epochs 5                                   # models\classifier.pt (synthetic MLP)
python -m src.evaluate --table                                        # comparison table (all numbers computed here)
python -m src.pipeline --extractor tagger --text "..." --question "..."
```

SemEval sentence classifiers (CPU, 5 epochs, seed 17; the first run downloads SemEval through `datasets`):

```powershell
python scripts\load_semeval.py                                        # data\processed\semeval_train.jsonl, semeval_test.jsonl
python -m src.classifier --semeval                                    # models\classifier_semeval.pt (MLP)
python -m src.classifier --semeval --bilstm                           # models\bilstm_semeval.pt (BiLSTM)
```

Optional LLM data (needs `ANTHROPIC_API_KEY` in your own terminal): `python scripts\generate_data.py --limit 1`. It writes `data/processed/synthetic_llm.jsonl` and does not touch the template data.

Training also runs in Google Colab: see `notebooks/train_colab.ipynb`.

## Evaluation fixture

`data/processed/gold.json` is a small, manually annotated project fixture. Run the local relation-extraction evaluation with:

```powershell
python -m src.evaluate
```

The evaluator reports micro-averaged precision, recall, and F1 for the full fixture, a deterministic 20% slice selected with seed 17, and a `verbs only` ablation. This fixture is for development checks, not a public benchmark. The held-out slice is small, is not stratified, and may contain examples similar to the rest; it does not establish generalization to new data. The project does not train on the fixture. See [REPORT.md](REPORT.md) for the detailed protocol, results, and limitations.

Two further evaluations, both sentence-level for the classifiers:

```powershell
python -m src.evaluate --semeval      # MLP and BiLSTM vs rules on the SemEval test set (2717) and on gold.json
python -m src.evaluate --gold-test    # rules, MLP and BiLSTM on data/processed/gold_test.json (90 sentences)
```

`data/processed/gold_test.json` is a second annotated set (90 sentences, 37.8% without a causal relation) written for this evaluation. It was not used for training, and the extraction rules were not changed to fit it. Sentences were drafted with an LLM assistant; labels have not been independently verified by a second annotator. [TODO автору: просмотреть 15-20 примеров и, если проверил, заменить формулировку на 'spot-checked by the author']. Relation-level scores are exact string matches of cause/effect phrases, so they are strict and mostly measure phrase form; only rules produce pairs.

## Results

Numbers from `python -m src.evaluate --semeval` and `python -m src.evaluate --gold-test` (sentence level for MLP and BiLSTM).

SemEval-2010 Task 8 test (2717 sentences, Cause-Effect vs other):

| Method | P | R | F1 |
|---|---|---|---|
| rules | 0.628 | 0.524 | 0.571 |
| MLP | 0.765 | 0.716 | 0.740 |
| BiLSTM | 0.667 | 0.829 | 0.739 |

gold_test (90 sentences, causal vs non-causal):

| Method | P | R | F1 |
|---|---|---|---|
| rules | 0.868 | 0.589 | 0.702 |
| MLP | 0.885 | 0.411 | 0.561 |
| BiLSTM | 0.826 | 0.339 | 0.481 |

Relation level on gold_test (exact string match of cause/effect pairs, rules only): P 0.214, R 0.161, F1 0.184.

Notes:
- On SemEval, MLP and BiLSTM have practically equal F1 (0.740 and 0.739). MLP is more precise (0.765 vs 0.667), BiLSTM more complete (recall 0.829 vs 0.716).
- Accuracy is left out of the tables because the positive class is rare (328 of 2717 SemEval test sentences).
- On `gold.json` (30 sentences) the rules get F1 = 1.0, but the rules were developed on that file, so this comparison is not fair. The classifiers get F1 0.783 (MLP) and 0.875 (BiLSTM) there.
- The MLP and BiLSTM classifiers decide whether a sentence contains a causal relation. They do not identify the cause and the effect.

## What the project can and cannot do

- In the default `rules` mode it detects only a limited set of explicit English causal constructions implemented in the extraction rules. The `hybrid` mode adds the trained tagger as a fallback for sentences the rules miss.
- It does not infer unstated causes, use world knowledge, or verify that a stated relation is scientifically true.
- The graph records what the input text says. A path is a chain of textual claims, not proof of real-world causation.
- Entity matching is lexical and can fail or become ambiguous when question wording differs from the text.
- Results depend on spaCy's English parser and the hand-written rules.
- The trained span tagger is trained only on synthetic data, so its results do not show how it performs on real text.
- The SemEval classifiers are trained on news-style sentences from a single dataset with entity markers removed; they tell whether a sentence is causal, not which phrases are the cause and effect.
- Answers are template-based; there is no trained answer generator, no multilingual support, and no bundled public benchmark.

## Простое объяснение проекта

Проект читает английский текст и находит явные фразы о причине и следствии, например «Drought leads to crop failure». Основной способ — набор правил на spaCy, которые разбирают грамматику предложения. Найденные пары становятся рёбрами графа: на вопрос система ищет цепочку от одного понятия к другому, например drought → crop failure → price rise, и показывает исходные предложения. Если правила ничего не нашли, гибридный режим использует BiLSTM-тэггер, который выделяет фрагменты причины и следствия; его обучали на шаблонных предложениях. Два классификатора на данных SemEval (MLP и BiLSTM) отвечают только на вопрос, есть ли в предложении причинная связь, и в граф не попадают. На SemEval они находят 72–83% причинных предложений, но не говорят, что именно является причиной. Это учебный прототип, а не система для реальных выводов.

## Текст для защиты на английском

Text-to-Logic Causal Engine is a hybrid NLP prototype. Its core is a set of hand-written spaCy rules. They read the grammar of each sentence and find explicit causal statements, such as "Drought leads to crop failure" or "Crop failure causes prices to rise", including connectives like "because of" and "therefore". Each relation becomes a directed edge in a NetworkX graph that keeps its source sentence. For a question, the system searches for a path between the question's entities and answers with the chain: drought, then crop failure, then price rise, citing the two supporting sentences.

For sentences the rules miss, the hybrid mode falls back to a BiLSTM span tagger built in PyTorch. It has its own multi-head self-attention layer and tags cause and effect spans. It was trained on template-generated sentences, so its quality on real text is not established.

The project also includes two sentence-level classifiers, an MLP and a BiLSTM, trained on SemEval-2010 Task 8 to decide whether a sentence states a cause-effect relation. They do not identify which phrase is the cause and which is the effect, so they do not feed the graph.

The results are reported as measured. On the SemEval test set of 2717 sentences, the rules reach F1 0.571, the MLP 0.740 and the BiLSTM 0.739. On a 90-sentence gold_test set, the rules reach F1 0.702, and the neural classifiers have lower recall. The rules score F1 1.0 on the 30-sentence gold file, but they were developed while looking at that file, so that number is not a fair test. The gold_test labels were drafted with an LLM assistant and have not been independently verified.

The limits are clear. The system handles only explicit constructions. It does not infer unstated causes, use world knowledge, or check whether a relation is true. The graph records what the text says, and answers are template-based. Inference runs on CPU and makes no API calls.

## Project structure

```text
src/preprocess.py  Load spaCy and parse English text
src/extract.py     Extract explicit cause-effect relations with rules
src/graph.py       Store relations and supporting sentences in a graph
src/reasoning.py   Find graph paths between question entities
src/generate.py    Render a template answer with evidence
src/spans.py       Tokenization and BIO labels for cause/effect spans
src/tagger.py      BiLSTM + multi-head attention span tagger (PyTorch)
src/train_tagger.py Train the tagger on synthetic data (dev split by hash)
src/extractors.py  Extraction modes: rules, model, hybrid
src/pipeline.py    Connect the components and provide the command-line demo
scripts/generate_data.py  Generate synthetic training data with the Anthropic API (only module that calls it)
notebooks/train_colab.ipynb  Training and evaluation on Google Colab (T4 GPU or CPU)
src/classifier.py  MLP and BiLSTM sentence classifiers (synthetic and SemEval training)
scripts/load_semeval.py  Download SemEval-2010 Task 8 and write binary train/test JSONL
src/evaluate.py    Score extraction against the annotated fixtures; --semeval and --gold-test compare methods
data/processed/    Annotated fixtures (gold.json, gold_test.json) and generated SemEval/synthetic JSONL
tests/             Automated checks for extraction and the pipeline
REPORT.md          Project report, evaluation protocol, and limitations
```


