# Подготовка корпусов

Подготовленные данные пишутся в JSONL с полями `id`, `doc_id`, `sentence`,
`cause`, `effect`, `cause_span`, `effect_span`, `lang`, `source`. Спаны —
полуоткрытые символьные диапазоны `[start, end)` в `sentence`.

## Causal News Corpus

Исходных файлов корпуса в репозитории нет. Положите экспорт в
`data/raw/causal_news.jsonl` (одна связь на строку) или JSON-массив объектов
в `data/raw/causal_news.json`. Обязательные поля строки: `sentence` (либо
`text`), `cause`, `effect`; допустимы опциональные `id`, `doc_id` (либо
`document_id`), `lang` (либо `language`), `cause_start`, `effect_start`.
Фразы причин и следствий должны присутствовать в предложении буквально;
опциональные start-координаты помогают выбрать нужное вхождение.

```powershell
python -m data.prepare.causal_news
```

При отсутствии файла скрипт сообщает ожидаемый путь и завершается без ошибки.

## SemEval-2010 Task 8

Исходных файлов корпуса в репозитории нет. Скопируйте официальный
`TRAIN_FILE.TXT` в `data/raw/SemEval2010_task8_training/TRAIN_FILE.TXT`, а
`TEST_FILE_FULL.TXT` в `data/raw/SemEval2010_task8_testing_keys/TEST_FILE_FULL.TXT`.
Ожидается оригинальный формат: номер и предложение с маркерами `<e1>…</e1>`,
`<e2>…</e2>` на одной строке, затем отношение на следующей. Сохраняются только
`Cause-Effect(e1,e2)` и `Cause-Effect(e2,e1)`; в первом случае e1 — причина,
во втором — следствие.

```powershell
python -m data.prepare.semeval
```

Результаты: `data/processed/semeval_cause_effect_train.jsonl` и `..._test.jsonl`.
Можно задать `--train`, `--test`, `--out-dir`; отсутствующий split пропускается.

## BIO для XLM-R

Конвертер требует fast tokenizer, загружает XLM-R по умолчанию. BIO метки:
`O`, `B-CAUSE`, `I-CAUSE`, `B-EFFECT`, `I-EFFECT`. Начальный сабтокен получает
метку слова, последующие сабтокены того же слова — `-100`; специальные токены
также имеют `-100`.

```powershell
python -m data.prepare.bio --input data/processed/semeval_cause_effect_train.jsonl --output data/processed/semeval_bio_train.jsonl
```
