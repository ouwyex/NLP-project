# Исправления слайдов и список «Future work»

Written for: команда и преподаватель, которые сверяют слайды с тем, что реально сделано.

## Что исправить на слайдах

| Слайд | Сейчас написано | Что реально | Исправление |
|---|---|---|---|
| 1 | «derives implicit conclusions by deduction» | Выводы — это путь в графе по явным связям, без правил логики | Формулировка: «строит цепочки по явным связям» |
| 2 | Datasets: e-SNLI/MNLI, EventStoryLine/Causal Corpora | Обучение на синтетике (шаблоны; LLM-генерация не дала валидных батчей). NLI-данные не использованы | Перенести e-SNLI/MNLI в Future work; указать источник данных |
| 2 | Key metrics: Accuracy на NLI, MRR/Hit@K, BLEU/Perplexity | Не считались | Оставить только P/R/F1 (сводная таблица из `evaluate --table`) и accuracy классификатора |
| 3 | «Knowledge graph: a vectorized graph»; «Symbolic logic engine: deduction algorithm» | Граф без векторов; нет движка логики, только поиск путей | Заменить на «граф NetworkX» и «поиск путей» |
| 3 | «Text synthesis: Chain-of-Thought» | Ответ — шаблон | Указать, что генерация шаблонная |
| 4 | TransE, LoRA, Graph-RAG, Seq2Seq, Cross-lingual RU/KZ, Multi-Head Attention | TransE, LoRA, Graph-RAG, Seq2Seq, RU/KZ не реализованы. Multi-head attention реализован в теггере | Перенести в Future work, кроме attention |
| 5 | «Drought indirectly causes prices to rise» как вывод модели | Это путь по двум явным связям, который строит поиск путей | Пояснить: путь по явным связям |
| 5 | «Takeaway: genuine multi-step reasoning» | Многошаговость — только цепочка длиной до нескольких связей | Смягчить формулировку |

## Future work (не реализовано)

- TransE: графовые эмбеддинги сущностей.
- LoRA / T5 / Seq2Seq: генерация ответа.
- Graph-RAG и метрики MRR / Hit@K для поиска цепочек.
- Мультиязычность (русский, казахский).
- Обучение на EventStoryLine и Causal-TimeBank (нужны локальные файлы и лицензия).
- Обучение на e-SNLI и MNLI и метрика accuracy на NLI.
- Реальные LLM-синтетические данные (генерация работает, но батчи пока не валидны — см. REPORT).
- BLEU / ROUGE / perplexity для ответов.

## Дополнение: правки от последнего прохода

- Слайд 2: заменить e-SNLI / MNLI / EventStoryLine и метрики Accuracy / MRR / Hit@K / BLEU / Perplexity на реально использованные: SemEval-2010 Task 8, `gold.json`, `gold_test.json`; метрики P / R / F1.
- Слайд 3–4: реализовано — правила, граф, BiLSTM-теггер с собственным multi-head attention, MLP- и BiLSTM-классификаторы предложений. В Future work переносятся: TransE, LoRA, Graph-RAG, Seq2Seq, RU/KZ, MRR / Hit@K, BLEU, e-SNLI / MNLI.
- Слайд 5: пояснить слово «inferred» как «derived from the chain of extracted statements».

## Готовый текст слайдов 2–4

**Слайд 2. Data and metrics**
- SemEval-2010 Task 8, binary (Cause-Effect vs other): train 8000, test 2717. Used to train the sentence classifiers.
- `gold.json`: 30 sentences, used as a development fixture.
- `gold_test.json`: 90 sentences, 37.8% without a causal relation. Not used for training or rule tuning; labels not independently verified.
- Metrics: precision, recall, F1. Sentence level for classifiers; exact match of cause/effect pairs for rules.

**Слайд 3. What is implemented**
- Rules on spaCy dependency parses extract cause → effect pairs.
- NetworkX graph; path search between the entities of a question.
- BiLSTM span tagger with its own multi-head self-attention (trained on template data).
- MLP and BiLSTM sentence classifiers (SemEval): detect whether a sentence is causal.
- Template answer with the supporting source sentences.

**Слайд 4. Results and future work**

| Set | Method | P | R | F1 |
|---|---|---|---|---|
| SemEval test (2717) | rules | 0.628 | 0.524 | 0.571 |
| SemEval test (2717) | MLP | 0.765 | 0.716 | 0.740 |
| SemEval test (2717) | BiLSTM | 0.667 | 0.829 | 0.739 |
| gold_test (90) | rules | 0.868 | 0.589 | 0.702 |
| gold_test (90) | MLP | 0.885 | 0.411 | 0.561 |
| gold_test (90) | BiLSTM | 0.826 | 0.339 | 0.481 |

Notes: on gold.json (30) rules score F1 1.0, but they were developed on that file. Classifiers do not identify cause and effect.

Future work: TransE, LoRA, Graph-RAG, Seq2Seq, RU/KZ, MRR / Hit@K, BLEU, e-SNLI / MNLI.

Source of all numbers: `python -m src.evaluate --semeval` and `python -m src.evaluate --gold-test`.
