---
base_model: xlm-roberta-base
library_name: peft
tags:
- base_model:adapter:xlm-roberta-base
- lora
- transformers
---

# XLM-R + LoRA cause/effect span tagger (experimental)

LoRA adapter (`r=32`, `alpha=64`, dropout 0.1, target modules `query`/`key`/`value`, PEFT 0.22.0)
on `xlm-roberta-base` (MIT license) for token classification with the BIO labels `O`, `B-CAUSE`,
`I-CAUSE`, `B-EFFECT`, `I-EFFECT`. Trained once (seed 42) on a Kaggle Tesla T4 with
`notebooks/train_xlmr_lora.ipynb`.

- Training data (English only): Causal News Corpus V2 relations and non-causal sentences (CC0-1.0)
  and SemEval-2010 Task 8 train Cause-Effect spans (license not stated by its Hugging Face card);
  see `kaggle_data/README.md`.
- Evaluation: strict span F1 0.527 (P 0.470, R 0.600) on the run's own document-level test split
  (639 sentences, CNC and SemEval-train documents); not the official hidden CNC test set.
  Details: `docs/xlmr_lora.md`, `docs/metrics_passport.md`.
- Not in git: `adapter_model.safetensors` and `tokenizer.json` (large binaries, git-ignored).
  Without them `src/model_tagger.py` cannot load the model.
- Use on Russian text is zero-shot; there is no Russian training data.

```python
from src.model_tagger import ModelTagger

tagger = ModelTagger("models/xlmr_cause_effect_lora")
print(tagger.extract_pairs("Rising interest rates led to a decline in housing sales."))
```
