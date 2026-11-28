# Данные для Kaggle: XLM-R LoRA

## Готовые файлы

В этой папке уже лежат `train.jsonl` и `validation.jsonl`, подготовленные из публичного CNC V2 / RECESS. В обучающий набор вошли только размеченные `train_subtask2.csv` (2 257 причинно-следственных связей); в validation — официальный размеченный `dev_subtask2.csv` (249 связей). Тестовые файлы корпуса не использовались. Проверка по `doc_id` подтвердила отсутствие пересечения документов между частями.

Каждая запись содержит исходное предложение, символьные Cause/Effect spans `[начало, конец)` и документный ID. Разметка `ARG0` преобразована в Cause, `ARG1` — в Effect. Повторные связи в предложении остаются отдельными записями.

Источник: [официальный репозиторий Causal News Corpus](https://github.com/tanfiona/CausalNewsCorpus), папка `data/V2`. В README датасета указаны состав и схема аннотаций. CNC V2 опубликован как RECESS под лицензией CC0-1.0.

## Запуск на Kaggle

Загрузите `train.jsonl` и `validation.jsonl` в корень Kaggle Dataset, прикрепите Dataset к ноутбуку и нажмите **Run All** на GPU. Имя папки в `/kaggle/input` должно совпадать с `DATA_DIR` в ноутбуке (`causal-bio` по умолчанию).

При желании файлы можно пересобрать из скачанной копии официального репозитория:

```powershell
python scripts/prepare_kaggle_cnc.py --source-dir path/to/CausalNewsCorpus/data/V2 --output-dir kaggle_data
```

## Про SemEval

Оригинальный SemEval `TRAIN_FILE.TXT` в текущем проекте отсутствует. `data/processed/semeval_train.jsonl` — классификационный экспорт без Cause/Effect границ; использовать его для токенной разметки нельзя. Чтобы преобразовать оригинальный training file, выполните:

```powershell
python -m data.prepare.semeval --train path/to/TRAIN_FILE.TXT --out-dir kaggle_data
```

Положите созданный `semeval_cause_effect_train.jsonl` рядом с двумя CNC JSONL и добавьте его в Kaggle Dataset. Ноутбук подхватит его автоматически. Для обучения используйте только SemEval train; test не включайте.

Ноутбук сохраняет чекпоинт после каждой эпохи в `/kaggle/working` и возобновляет обучение с последнего полного чекпоинта. Итоговый архив адаптера сохраняется там же. Модуль [model_tagger.py](../src/model_tagger.py) загружает распакованный адаптер и возвращает пары `(cause, effect)` для интерфейса `evaluate_predictions`.

## BIO и метрики

Ноутбук выравнивает символьные Cause/Effect spans с токенами и строит BIO-разметку. Последующие субтокены одного слова не участвуют в loss; пересекающиеся Cause/Effect слова игнорируются. Метрики seqeval считаются на валидационной части с точным совпадением BIO-spans.

## Дополнительные файлы (добавлены для второго запуска)

- `semeval_cause_effect_train.jsonl` — 1003 пары Cause-Effect из SemEval-2010 Task 8 (только train) с границами сущностей; собран `scripts/download_semeval_spans.py`. Спаны — короткие именные группы, как в `gold_test`.
- `negatives_train.jsonl` — 1606 некаузальных предложений CNC V2 (`label=0` из `train_subtask1.csv` и `dev_subtask1.csv`), все токены `O`. Без них модель не видела отрицательных примеров.
- `causal-bio.zip` — все четыре файла одним архивом для загрузки в Kaggle Dataset.
