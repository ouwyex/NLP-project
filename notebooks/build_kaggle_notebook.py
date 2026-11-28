"""Build the project-owned Kaggle notebook for XLM-R + LoRA training."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "train_xlmr_lora.ipynb"
cells: list[dict] = []


def md(source: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)})


def code(source: str) -> None:
    cells.append({
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": source.splitlines(True),
    })


md("""# XLM-R + LoRA: cause and effect extraction

This notebook trains a token classifier on CNC V2 and saves a LoRA adapter that `src/model_tagger.py` can load.

Protocol: the published `train.jsonl` and `validation.jsonl` files and the optional `semeval_cause_effect_train.jsonl` are merged, then split into **train / validation / test by `doc_id`**. Identical sentences also stay in the same split. Validation selects the best checkpoint; test is used only after training. The official hidden CNC V2 test set is not included.

The `cause_span` and `effect_span` annotations are half-open character ranges `[start, end)` in the original `sentence`. BIO tags are assigned to words and punctuation marks; non-initial XLM-R subtokens are excluded from the loss. Words labeled both CAUSE and EFFECT are excluded.

Before running, attach a Kaggle dataset with `train.jsonl` and `validation.jsonl`. The path can be set with `CAUSAL_DATA_DIR`; locally the notebook also finds `kaggle_data/`.
""")

md("## 0. Installation and reproducible configuration")
code("""# Kaggle usually ships PyTorch already. Major versions are bounded so that the Trainer API stays compatible.
%pip -q install "transformers>=4.46,<6" "peft>=0.13,<1" "datasets>=2.14,<6" "seqeval>=1.2,<2" accelerate
""")

code("""import os
import re
import json
import math
import random
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers
import peft
import datasets
import seqeval
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from seqeval.metrics import classification_report, precision_score, recall_score, f1_score
from seqeval.scheme import IOB2
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed as hf_set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

# All run-specific settings live here.
MODEL_NAME = os.environ.get("MODEL_NAME", "xlm-roberta-base")
DATA_DIR = Path(os.environ.get("CAUSAL_DATA_DIR", "/kaggle/input/causal-bio"))
DEFAULT_WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd() / "outputs"
WORK_DIR = Path(os.environ.get("CAUSAL_WORK_DIR", str(DEFAULT_WORK_DIR)))
OUT_DIR = WORK_DIR / "xlmr_cause_effect_lora"
MAX_LENGTH = 256
SEED = int(os.environ.get("CAUSAL_SEED", "42"))
RUN_ID = os.environ.get("CAUSAL_RUN_ID", "default")
CHECKPOINT_DIR = WORK_DIR / f"xlmr_checkpoints_{RUN_ID}"
SPLIT = (0.70, 0.15, 0.15)  # train / validation / test; assigned by document groups
EPOCHS = 15  # early stopping (patience 4 on validation F1) usually ends the run sooner
LEARNING_RATE = 3e-4
TRAIN_BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 2
EVAL_BATCH_SIZE = 16
LORA_TARGET_MODULES = ["q_lin", "k_lin", "v_lin"] if "distilbert" in MODEL_NAME.lower() else ["query", "key", "value"]
LORA = {
    "r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.1,
    "target_modules": LORA_TARGET_MODULES,
}

LABELS = ["O", "B-CAUSE", "I-CAUSE", "B-EFFECT", "I-EFFECT"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}
# Match src/model_tagger.py so training and inference segment punctuation identically.
TOKEN_RE = re.compile(r"\\w+|[^\\w\\s]", re.UNICODE)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
hf_set_seed(SEED)
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("Python", os.sys.version.split()[0])
print("PyTorch", torch.__version__, "Transformers", transformers.__version__, "PEFT", peft.__version__)
print("Device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("LoRA target modules:", LORA_TARGET_MODULES)
""")

md("## 1. Loading and checking the data")
code("""def resolve_data_dir(configured: Path) -> Path:
    candidates = [configured, Path("kaggle_data"), Path.cwd() / "kaggle_data"]
    for candidate in candidates:
        if (candidate / "train.jsonl").is_file() and (candidate / "validation.jsonl").is_file():
            return candidate

    kaggle_input = Path("/kaggle/input")
    pairs = []
    if kaggle_input.is_dir():
        for train_path in kaggle_input.rglob("train.jsonl"):
            valid_path = train_path.with_name("validation.jsonl")
            if valid_path.is_file():
                pairs.append(train_path.parent)
    if len(pairs) == 1:
        return pairs[0]
    if len(pairs) > 1:
        raise FileNotFoundError(
            "Several train/validation datasets were found. Set CAUSAL_DATA_DIR to the intended folder: "
            + ", ".join(map(str, pairs[:5]))
        )
    raise FileNotFoundError(
        "Expected train.jsonl and validation.jsonl. Attach the prepared CNC dataset or set CAUSAL_DATA_DIR."
    )


DATA_DIR = resolve_data_dir(DATA_DIR)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


train_rows = read_jsonl(DATA_DIR / "train.jsonl")
validation_rows = read_jsonl(DATA_DIR / "validation.jsonl")
semeval_path = DATA_DIR / "semeval_cause_effect_train.jsonl"
semeval_rows = read_jsonl(semeval_path) if semeval_path.is_file() else []
for row in semeval_rows:
    source_doc_id = row.get("doc_id", row.get("id"))
    if source_doc_id is None:
        raise ValueError("SemEval rows need doc_id or id for document-level splitting")
    row["doc_id"] = f"semeval:{source_doc_id}"
negatives_path = DATA_DIR / "negatives_train.jsonl"
negative_rows = read_jsonl(negatives_path) if negatives_path.is_file() else []
raw_rows = train_rows + validation_rows + semeval_rows + negative_rows
print(f"CNC train: {len(train_rows):,}; CNC validation: {len(validation_rows):,}; SemEval train: {len(semeval_rows):,}; "
      f"CNC non-causal negatives: {len(negative_rows):,}")
print("Example fields:", sorted(raw_rows[0]))
""")

code("""def parse_span(value, text: str, row_id: str, field: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{row_id}: {field} must be a [start, end] character interval")
    start, end = int(value[0]), int(value[1])
    if start < 0 or start >= end or end > len(text):
        raise ValueError(f"{row_id}: out-of-range {field}={value!r} for sentence of length {len(text)}")
    return start, end


# Pool the supplied train/dev rows before making our own three-way split. This also
# handles source datasets whose original train/dev files share a doc_id.
grouped = {}
for row_number, row in enumerate(raw_rows):
    text = row.get("sentence")
    doc_id = row.get("doc_id")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Row {row_number}: missing non-empty sentence")
    if doc_id is None or str(doc_id).strip() == "":
        raise ValueError(f"Row {row_number}: doc_id is required for leak-free splitting")
    doc_id = str(doc_id)
    key = text
    item = grouped.setdefault(key, {
        "sentence": text, "doc_ids": set(), "CAUSE": set(), "EFFECT": set(), "n_rel": 0,
    })
    item["doc_ids"].add(doc_id)
    if row.get("cause_span") is None and row.get("effect_span") is None:
        continue  # negative sentence: all tokens stay "O"
    item["CAUSE"].add(parse_span(row.get("cause_span"), text, str(row.get("id", row_number)), "cause_span"))
    item["EFFECT"].add(parse_span(row.get("effect_span"), text, str(row.get("id", row_number)), "effect_span"))
    item["n_rel"] += 1

sentences = list(grouped.values())
print(f"Pooled {len(raw_rows):,} relation rows into {len(sentences):,} unique sentences")
print(f"Document ids: {len({d for e in sentences for d in e['doc_ids']}):,}")
""")

md("## 2. BIO labels and a leak-free split")
code("""def assign_splits(examples):
    # Documents sharing an exact sentence are joined into one component too.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    sentence_docs = defaultdict(set)
    for example in examples:
        for doc_id in example["doc_ids"]:
            find(doc_id)
            sentence_docs[example["sentence"]].add(doc_id)
    for docs in sentence_docs.values():
        docs = sorted(docs)
        for doc_id in docs[1:]:
            union(docs[0], doc_id)

    components = defaultdict(list)
    for doc_id in parent:
        components[find(doc_id)].append(doc_id)
    groups = list(components.values())
    if len(groups) < 3:
        raise ValueError("Need at least three independent document groups for train/validation/test")
    random.Random(SEED).shuffle(groups)
    n_train = max(1, int(SPLIT[0] * len(groups)))
    n_validation = max(1, int(SPLIT[1] * len(groups)))
    if n_train + n_validation >= len(groups):
        n_train = max(1, len(groups) - 2)
        n_validation = 1
    partitions = {
        "train": groups[:n_train],
        "validation": groups[n_train:n_train + n_validation],
        "test": groups[n_train + n_validation:],
    }
    doc_to_split = {
        doc_id: name for name, buckets in partitions.items()
        for component in buckets for doc_id in component
    }
    split_examples = {name: [] for name in partitions}
    for example in examples:
        owners = {doc_to_split[d] for d in example["doc_ids"]}
        if len(owners) != 1:
            raise AssertionError(f"Sentence assigned to multiple splits: {example['sentence']!r}")
        split_examples[owners.pop()].append(example)

    # Assert both document and exact-sentence separation before tokenization.
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        left_docs = {d for e in split_examples[left] for d in e["doc_ids"]}
        right_docs = {d for e in split_examples[right] for d in e["doc_ids"]}
        left_text = {e["sentence"] for e in split_examples[left]}
        right_text = {e["sentence"] for e in split_examples[right]}
        assert not left_docs & right_docs, f"doc_id leakage between {left} and {right}"
        assert not left_text & right_text, f"sentence leakage between {left} and {right}"
    return split_examples, doc_to_split


def word_tags(example):
    text = example["sentence"]
    tokens = [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
    role_hits = [set() for _ in tokens]
    role_starts = [set() for _ in tokens]
    for role in ("CAUSE", "EFFECT"):
        for start, end in sorted(example[role]):
            hits = [i for i, (_, left, right) in enumerate(tokens) if left < end and right > start]
            if not hits:
                raise ValueError(f"Could not align {role} span {(start, end)} in {text!r}")
            if tokens[hits[0]][1] > start or tokens[hits[-1]][2] < end:
                raise ValueError(f"Span {(start, end)} is not covered by tokens in {text!r}")
            role_starts[hits[0]].add(role)
            for i in hits:
                role_hits[i].add(role)

    tags = []
    for i, roles in enumerate(role_hits):
        if len(roles) > 1:
            tags.append(None)
        elif not roles:
            tags.append("O")
        else:
            role = next(iter(roles))
            previous_is_role = i > 0 and role_hits[i - 1] == {role}
            prefix = "I" if previous_is_role and role not in role_starts[i] else "B"
            tags.append(f"{prefix}-{role}")
    return tokens, tags


for example in sentences:
    example["tokens"], example["tags"] = word_tags(example)

splits, doc_to_split = assign_splits(sentences)
for split_name, examples in splits.items():
    print(f"{split_name:10s}: {len(examples):5,} sentences | "
          f"{len({d for e in examples for d in e['doc_ids']}):,} docs | "
          f"{sum(e['n_rel'] for e in examples):,} relation rows")
""")

code("""def encode_examples(examples, tokenizer):
    features = []
    for start in range(0, len(examples), 32):
        chunk = examples[start:start + 32]
        batch = tokenizer(
            [[token for token, _, _ in e["tokens"]] for e in chunk],
            is_split_into_words=True, truncation=True, max_length=MAX_LENGTH,
        )
        for i, example in enumerate(chunk):
            word_ids = batch.word_ids(batch_index=i)
            labels, previous = [], None
            present_words = set()
            for word_id in word_ids:
                if word_id is None:
                    labels.append(-100)
                elif word_id != previous:
                    present_words.add(word_id)
                    tag = example["tags"][word_id]
                    labels.append(-100 if tag is None else LABEL2ID[tag])
                else:
                    labels.append(-100)  # only the first subtoken represents a word
                previous = word_id
            example["n_kept"] = max(present_words, default=-1) + 1
            example["word_ids"] = word_ids
            features.append({key: batch[key][i] for key in batch.keys()} | {"labels": labels})

    columns = {key: [feature[key] for feature in features] for key in features[0]}
    return Dataset.from_dict(columns)


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
if not tokenizer.is_fast:
    raise ValueError("A fast tokenizer is required for word-to-subtoken alignment")
datasets_by_split = {name: encode_examples(examples, tokenizer) for name, examples in splits.items()}
for name, examples in splits.items():
    truncated = sum(e["n_kept"] < len(e["tokens"]) for e in examples)
    conflicts = sum(tag is None for e in examples for tag in e["tags"])
    print(f"{name:10s}: truncated sentences={truncated:,}; conflicting words ignored={conflicts:,}")
""")

md("## 3. Model and training")
code(r"""base_model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    id2label=ID2LABEL,
    label2id=LABEL2ID,
)
model = get_peft_model(
    base_model,
    LoraConfig(task_type=TaskType.TOKEN_CLS, bias="none", **LORA),
)
trainable, total = model.get_nb_trainable_parameters()
print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")


def repair_iob(tags):
    fixed, previous = [], None
    for tag in tags:
        if tag.startswith("I-") and previous != tag[2:]:
            tag = "B-" + tag[2:]
        fixed.append(tag)
        previous = tag[2:] if tag != "O" else None
    return fixed


def normalize_visible_tags(example, predicted):
    # Match test evaluation: ignore conflicting/truncated words and block spans across them.
    gold, pred = [], []
    for i, gold_tag in enumerate(example["tags"]):
        visible = i < example["n_kept"] and gold_tag is not None
        gold.append(gold_tag if visible else "O")
        pred.append(predicted[i] if visible else "O")
    return repair_iob(gold), repair_iob(pred)


def word_predictions(example, row_pred_ids):
    tags = ["O"] * len(example["tokens"])
    seen = set()
    for position, word_id in enumerate(example["word_ids"]):
        if word_id is not None and word_id not in seen:
            if position >= len(row_pred_ids):
                raise ValueError("Validation logits do not align with the encoded word ids")
            tags[word_id] = ID2LABEL[int(row_pred_ids[position])]
            seen.add(word_id)
    return tags


def compute_metrics(prediction):
    logits, _gold_ids = prediction
    if isinstance(logits, tuple):
        logits = logits[0]
    pred_ids = np.argmax(logits, axis=-1)
    if len(pred_ids) != len(splits["validation"]):
        raise ValueError("Validation predictions are not aligned with the validation examples")

    gold_sequences, pred_sequences = [], []
    for example, row_pred_ids in zip(splits["validation"], pred_ids):
        gold_tags, pred_tags = normalize_visible_tags(
            example, word_predictions(example, row_pred_ids)
        )
        gold_sequences.append(gold_tags)
        pred_sequences.append(pred_tags)

    options = {"mode": "strict", "scheme": IOB2, "zero_division": 0}
    counts = Counter(tag for sequence in pred_sequences for tag in sequence)
    visible_tokens = sum(counts.values())
    metrics = {
        "precision": precision_score(gold_sequences, pred_sequences, **options),
        "recall": recall_score(gold_sequences, pred_sequences, **options),
        "f1": f1_score(gold_sequences, pred_sequences, **options),
    }
    for label in LABELS:
        metric_label = label.replace("-", "_")
        metrics[f"pred_token_count_{metric_label}"] = float(counts[label])
        metrics[f"pred_token_share_{metric_label}"] = (
            counts[label] / visible_tokens if visible_tokens else 0.0
        )
    return metrics

training_args = TrainingArguments(
    output_dir=str(CHECKPOINT_DIR),
    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    weight_decay=0.01,
    warmup_ratio=0.1,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    fp16=torch.cuda.is_available(),
    seed=SEED,
    data_seed=SEED,
    report_to="none",
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=datasets_by_split["train"],
    eval_dataset=datasets_by_split["validation"],
    data_collator=DataCollatorForTokenClassification(tokenizer),
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=4)],
)
last_checkpoint = get_last_checkpoint(str(CHECKPOINT_DIR)) if CHECKPOINT_DIR.exists() else None
print("Resume checkpoint:", last_checkpoint or "none; starting a new run")
started = time.time()
trainer.train(resume_from_checkpoint=last_checkpoint)
train_minutes = round((time.time() - started) / 60, 2)
training_history = list(trainer.state.log_history)
validation_metrics = trainer.evaluate()
print("Selected checkpoint:", trainer.state.best_model_checkpoint)
print("Best validation F1:", trainer.state.best_metric)
print("Selected-checkpoint validation metrics:", validation_metrics)
validation_frequency = {
    label: {
        "count": int(validation_metrics.get(f"eval_pred_token_count_{label.replace('-', '_')}", 0)),
        "share": round(float(validation_metrics.get(f"eval_pred_token_share_{label.replace('-', '_')}", 0.0)), 4),
    }
    for label in LABELS
}
print("Validation predicted tag frequencies:", validation_frequency)
""")

md("## 4. One-time evaluation on the held-out test split")
code(r"""def decode_spans(tags):
    spans, active, start = [], None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        if tag == "O" or tag.startswith("B-") or (active and tag[2:] != active):
            if active is not None:
                spans.append((active, start, i))
                active, start = None, None
        if tag.startswith(("B-", "I-")):
            role = tag[2:]
            if active is None:
                active, start = role, i
    return spans


def partial_scores(gold_sequences, pred_sequences):
    matched = predicted_count = gold_count = 0
    for gold_tags, pred_tags in zip(gold_sequences, pred_sequences):
        gold_spans, pred_spans = decode_spans(gold_tags), decode_spans(pred_tags)
        gold_count += len(gold_spans)
        predicted_count += len(pred_spans)
        candidates = []
        for pi, pred_span in enumerate(pred_spans):
            for gi, gold_span in enumerate(gold_spans):
                if pred_span[0] == gold_span[0] and max(pred_span[1], gold_span[1]) < min(pred_span[2], gold_span[2]):
                    overlap = min(pred_span[2], gold_span[2]) - max(pred_span[1], gold_span[1])
                    candidates.append((overlap, pi, gi))
        used_pred, used_gold = set(), set()
        for _, pi, gi in sorted(candidates, reverse=True):
            if pi not in used_pred and gi not in used_gold:
                used_pred.add(pi)
                used_gold.add(gi)
                matched += 1
    precision = matched / predicted_count if predicted_count else 0.0
    recall = matched / gold_count if gold_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


validation_compute_metrics = trainer.compute_metrics
trainer.compute_metrics = None  # Test predictions are analyzed with the same explicit word-level normalization below.
try:
    test_output = trainer.predict(datasets_by_split["test"])
finally:
    trainer.compute_metrics = validation_compute_metrics
test_logits = test_output.predictions[0] if isinstance(test_output.predictions, tuple) else test_output.predictions
test_ids = np.argmax(test_logits, axis=-1)
test_predictions, test_confidences = [], []
for example, row_ids, row_logits in zip(splits["test"], test_ids, test_logits):
    tags = ["O"] * len(example["tokens"])
    confidence = [1.0] * len(example["tokens"])
    seen = set()
    for position, word_id in enumerate(example["word_ids"]):
        if word_id is not None and word_id not in seen:
            scores = torch.softmax(torch.tensor(row_logits[position], dtype=torch.float32), dim=-1).numpy()
            label_id = int(row_ids[position])
            tags[word_id] = ID2LABEL[label_id]
            confidence[word_id] = float(scores[label_id])
            seen.add(word_id)
    test_predictions.append(tags)
    test_confidences.append(confidence)

gold_eval, pred_eval = zip(*[
    normalize_visible_tags(example, prediction)
    for example, prediction in zip(splits["test"], test_predictions)
])
gold_eval, pred_eval = list(gold_eval), list(pred_eval)
strict_options = {"mode": "strict", "scheme": IOB2, "zero_division": 0}
test_metrics = {
    "strict_precision": precision_score(gold_eval, pred_eval, **strict_options),
    "strict_recall": recall_score(gold_eval, pred_eval, **strict_options),
    "strict_f1": f1_score(gold_eval, pred_eval, **strict_options),
    "partial": partial_scores(gold_eval, pred_eval),
    "by_entity": classification_report(
        gold_eval, pred_eval, mode="strict", scheme=IOB2, output_dict=True, zero_division=0
    ),
    "sentences": len(splits["test"]),
    "documents": len({d for e in splits["test"] for d in e["doc_ids"]}),
    "relation_rows": sum(e["n_rel"] for e in splits["test"]),
    "selection_metric": "strict span F1 on validation",
}
print("Strict span-level report (test):")
print(classification_report(gold_eval, pred_eval, mode="strict", scheme=IOB2, digits=4, zero_division=0))
print("Partial span overlap:", test_metrics["partial"])
""")

md("## 5. Errors and examples")
code(r"""def classify_errors(gold_tags, pred_tags):
    gold_spans, pred_spans = decode_spans(gold_tags), decode_spans(pred_tags)
    used_gold, used_pred, matched_categories = set(), set(), {}

    # Match exact spans first, then assign each remaining prediction to at most
    # one overlapping gold span. This keeps duplicate predictions spurious.
    for pi, pred_span in enumerate(pred_spans):
        exact_gold = next(
            (gi for gi, gold_span in enumerate(gold_spans)
             if gi not in used_gold and gold_span == pred_span),
            None,
        )
        if exact_gold is not None:
            used_gold.add(exact_gold)
            used_pred.add(pi)
            matched_categories[exact_gold] = "exact"

    candidates = []
    for gi, gold_span in enumerate(gold_spans):
        if gi in used_gold:
            continue
        for pi, pred_span in enumerate(pred_spans):
            if pi in used_pred:
                continue
            overlap = min(pred_span[2], gold_span[2]) - max(pred_span[1], gold_span[1])
            if overlap > 0:
                same_role = pred_span[0] == gold_span[0]
                candidates.append((same_role, overlap, pi, gi))
    for same_role, _, pi, gi in sorted(candidates, reverse=True):
        if pi in used_pred or gi in used_gold:
            continue
        used_pred.add(pi)
        used_gold.add(gi)
        matched_categories[gi] = "boundary" if same_role else "role"

    errors = [
        {"role": gold_span[0], "category": matched_categories.get(gi, "missed")}
        for gi, gold_span in enumerate(gold_spans)
    ]
    for pi, pred_span in enumerate(pred_spans):
        if pi not in used_pred:
            errors.append({"role": pred_span[0], "category": "spurious"})
    return errors


error_counts = Counter()
error_examples = defaultdict(list)
for example, gold_tags, pred_tags, confidence in zip(splits["test"], gold_eval, pred_eval, test_confidences):
    for error in classify_errors(gold_tags, pred_tags):
        key = f"{error['category']}:{error['role']}"
        error_counts[key] += 1
        if len(error_examples[key]) < 3:
            error_examples[key].append({
                "sentence": example["sentence"],
                "gold": gold_tags,
                "predicted": pred_tags,
                "mean_confidence": round(float(np.mean([
                    confidence[i] for i, tag in enumerate(example["tags"])
                    if i < example["n_kept"] and tag is not None
                ])), 3) if any(
                    i < example["n_kept"] and tag is not None
                    for i, tag in enumerate(example["tags"])
                ) else None,
            })
print("Error categories:", dict(sorted(error_counts.items())))
for key, examples in error_examples.items():
    print(f"\n{key}")
    for example in examples:
        print(" ", example["sentence"])
""")

md("## 6. Training curves and results table")
code(r"""epoch_rows = {}
for row in training_history:
    if "epoch" not in row:
        continue
    epoch = round(float(row["epoch"]), 4)
    epoch_rows.setdefault(epoch, {}).update(row)

print("epoch | train_loss | validation_loss | validation_precision | validation_recall | validation_f1")
for epoch, row in sorted(epoch_rows.items()):
    print("{epoch!s:>5} | {loss!s:>10} | {eval_loss!s:>15} | {eval_precision!s:>20} | {eval_recall!s:>17} | {eval_f1!s:>13}".format(
        epoch=epoch, loss=row.get("loss", ""), eval_loss=row.get("eval_loss", ""),
        eval_precision=row.get("eval_precision", ""), eval_recall=row.get("eval_recall", ""),
        eval_f1=row.get("eval_f1", ""),
    ))
print("Selected checkpoint summary:", {
    "checkpoint": trainer.state.best_model_checkpoint,
    "validation_loss": round(float(validation_metrics["eval_loss"]), 4),
    "validation_precision": round(float(validation_metrics["eval_precision"]), 4),
    "validation_recall": round(float(validation_metrics["eval_recall"]), 4),
    "validation_f1": round(float(validation_metrics["eval_f1"]), 4),
    "test_strict_precision": round(test_metrics["strict_precision"], 4),
    "test_strict_recall": round(test_metrics["strict_recall"], 4),
    "test_strict_f1": round(test_metrics["strict_f1"], 4),
    "test_partial_f1": round(test_metrics["partial"]["f1"], 4),
    "trainable_parameters": trainable,
    "training_minutes": train_minutes,
})
""")

md("## 7. Demo on new sentences")
code("""@torch.inference_mode()
def predict_sentence(text):
    tokens = [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
    if not tokens:
        return []
    encoding = tokenizer(
        [token for token, _, _ in tokens], is_split_into_words=True,
        truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
    )
    word_ids = encoding.word_ids(batch_index=0)
    device = next(trainer.model.parameters()).device
    inputs = {key: value.to(device) for key, value in encoding.items()}
    probabilities = torch.softmax(trainer.model(**inputs).logits[0].float(), dim=-1).cpu().numpy()
    tags, seen = ["O"] * len(tokens), set()
    confidence = [1.0] * len(tokens)
    for position, word_id in enumerate(word_ids):
        if word_id is not None and word_id not in seen:
            label_id = int(np.argmax(probabilities[position]))
            tags[word_id] = ID2LABEL[label_id]
            confidence[word_id] = float(probabilities[position, label_id])
            seen.add(word_id)

    found = []
    for role, start, end in decode_spans(tags):
        left, right = tokens[start][1], tokens[end - 1][2]
        found.append({"role": role, "text": text[left:right], "start": left, "end": right,
                      "confidence": round(float(np.mean(confidence[start:end])), 3)})
    print(text)
    print(found or "No CAUSE/EFFECT spans predicted")
    return found


for sentence in (
    "The factory closed because heavy flooding damaged the equipment.",
    "Rising interest rates led to a decline in housing sales.",
    "The meeting started on time.",
):
    predict_sentence(sentence)
""")

md("## 8. Saving the adapter and the report")
code(r"""OUT_DIR.mkdir(parents=True, exist_ok=True)
trainer.model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)

split_doc_ids = {
    name: sorted({doc_id for example in examples for doc_id in example["doc_ids"]})
    for name, examples in splits.items()
}
run_card = {
    "run_id": RUN_ID,
    "base_model": MODEL_NAME,
    "labels": LABELS,
    "max_length": MAX_LENGTH,
    "seed": SEED,
    "split_ratios": dict(zip(("train", "validation", "test"), SPLIT)),
    "split_sizes_sentences": {name: len(examples) for name, examples in splits.items()},
    "split_doc_ids": split_doc_ids,
    "lora": LORA,
    "training": {
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "per_device_train_batch_size": TRAIN_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "weight_decay": 0.01,
        "trainable_parameters": trainable,
        "training_minutes": train_minutes,
    },
    "best_checkpoint": trainer.state.best_model_checkpoint,
    "best_validation_f1": trainer.state.best_metric,
    "selected_validation_metrics": validation_metrics,
    "test_metrics": test_metrics,
    "errors": dict(error_counts),
    "data_dir": str(DATA_DIR),
    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "versions": {
        "torch": torch.__version__,
        "transformers": getattr(transformers, "__version__", "unknown"),
        "peft": getattr(peft, "__version__", "unknown"),
        "datasets": getattr(datasets, "__version__", "unknown"),
        "seqeval": getattr(seqeval, "__version__", "unknown"),
    },
}
(OUT_DIR / "run_card.json").write_text(json.dumps(run_card, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
(OUT_DIR / "test_metrics.json").write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT_DIR / "error_analysis.json").write_text(json.dumps({
    "counts": dict(error_counts), "examples": dict(error_examples),
}, ensure_ascii=False, indent=2), encoding="utf-8")
with (OUT_DIR / "test_predictions.jsonl").open("w", encoding="utf-8", newline="\n") as destination:
    for example, gold_tags, pred_tags in zip(splits["test"], gold_eval, pred_eval):
        destination.write(json.dumps({
            "sentence": example["sentence"], "tokens": [t[0] for t in example["tokens"]],
            "gold_tags": gold_tags, "predicted_tags": pred_tags,
            "doc_ids": sorted(example["doc_ids"]),
        }, ensure_ascii=False) + "\n")
with (OUT_DIR / "training_history.json").open("w", encoding="utf-8") as destination:
    json.dump(training_history, destination, ensure_ascii=False, indent=2, default=str)

# Keep the model package separate from Trainer checkpoints so the download is small.
archive_path = WORK_DIR / "xlmr_cause_effect_lora.zip"
with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in OUT_DIR.iterdir():
        if path.is_file():
            archive.write(path, path.relative_to(WORK_DIR))
print("Adapter and report:", OUT_DIR)
print("Downloadable archive:", archive_path)
""")

md("""### Loading into the project

Copy the unpacked adapter folder to `models/xlmr_cause_effect_lora/`, then:

```python
from src.model_tagger import ModelTagger

tagger = ModelTagger("models/xlmr_cause_effect_lora")
print(tagger.extract_pairs("Rising interest rates led to a decline in housing sales."))
```

The archive contains the LoRA adapter, the tokenizer, `run_card.json`, the metrics and the test-split predictions. The test result applies only to this document-level split of CNC train/dev; it is not an evaluation on the official hidden CNC test set.
""")


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Wrote {OUTPUT} ({len(cells)} cells)")
