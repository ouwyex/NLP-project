# XLM-R LoRA: модель в проекте и запуск на Kaggle

В `models/xlmr_cause_effect_lora.zip` лежит переданный архив адаптера. Он также распакован в `models/xlmr_cause_effect_lora/`, откуда его загружает `src/model_tagger.py`.

## Использование в оценщике

Модуль возвращает список пар `(cause, effect)` на каждую запись. Его можно передать в существующий `evaluate_predictions` без изменения `eval/evaluate_extraction.py`:

```python
from eval.evaluate_extraction import evaluate_predictions, load_records
from src.model_tagger import ModelTagger

records = load_records("data/processed/gold_test.json")
tagger = ModelTagger("models/xlmr_cause_effect_lora")
predictions = tagger.predict_records(records)
report = evaluate_predictions(predictions, records)
print(report["pair_level"]["overall"])
```

При первом запуске нужны установленные `torch`, `transformers` и `peft`, а базовая модель `xlm-roberta-base` должна быть в Hugging Face cache либо доступна для загрузки. Архив содержит токенизатор и LoRA-веса, но не полные веса базовой модели.

## Kaggle

Откройте `notebooks/train_xlmr_lora.ipynb`, подключите Kaggle Dataset с `train.jsonl` и `validation.jsonl`, выберите GPU T4 или P100 и выполните ноутбук. Настройки по умолчанию: 4 эпохи, learning rate `2e-4`, LoRA `r=16`, `alpha=32`, fp16 на GPU и эффективный batch size 16 (8 примеров × 2 шага накопления). Для XLM-R используются `query` и `value`; если задан `MODEL_NAME=distilbert-base-multilingual-cased`, ноутбук автоматически переключает target modules на `q_lin` и `v_lin`, которые есть в DistilBERT.

Чекпоинты сохраняются в `/kaggle/working/xlmr_checkpoints_default` после каждой эпохи. При повторном запуске ноутбук продолжает с последнего полного чекпоинта. Чтобы начать отдельный запуск, задайте новое значение `CAUSAL_RUN_ID`. Финальный адаптер, токенизатор и zip-архив сохраняются в `/kaggle/working`.

## Данные и ограничения

Текущий Kaggle data archive содержит CNC V2 train/dev. Оригинальный SemEval `TRAIN_FILE.TXT` в проекте отсутствует; имеющийся `data/processed/semeval_train.jsonl` не содержит позиционных Cause/Effect spans и для token classification не подходит. Поэтому переданный адаптер обучен на CNC, без SemEval. Чтобы добавить SemEval:

```powershell
python -m data.prepare.semeval --train data/raw/SemEval2010_task8_training/TRAIN_FILE.TXT --out-dir kaggle_data
```

Положите созданный `kaggle_data/semeval_cause_effect_train.jsonl` рядом с CNC JSONL и включите его в Kaggle Dataset. Ноутбук загрузит его автоматически и включит `doc_id` в разбиение. Используйте только SemEval train; SemEval test добавлять нельзя.

По `models/xlmr_cause_effect_lora/test_metrics.json` strict span F1 на внутреннем test split (639 предложений CNC V2, 955 gold entities) — `0.527` (precision `0.470`, recall `0.600`); partial-match F1 — `0.698`. Лучший checkpoint по dev F1 — `0.546` (`run_card.json`). Это готовый для загрузки артефакт, но качество следует считать предварительным; это не оценка на официальном скрытом CNC test set.
