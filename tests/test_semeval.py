import json
from pathlib import Path

import torch

from scripts.load_semeval import strip_markers
from src.classifier import BiLSTMClassifier, load_binary_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_strip_markers_removes_entity_tags_and_normalizes_spaces():
    text = "The <e1>mold</e1> caused the <e2>damage</e2> to  the  wall."
    assert strip_markers(text) == "The mold caused the damage to the wall."


def test_bilstm_output_shape_and_padding_is_ignored():
    m = BiLSTMClassifier(10, emb_dim=8, hidden=8).eval()
    ids = torch.tensor([[2, 3, 4, 5], [6, 7, 0, 0]])
    alone = m(torch.tensor([[6, 7]]))
    padded = m(ids)
    assert padded.shape == (2,)
    # the padded row must score the same as the unpadded sequence (packed LSTM ignores pads)
    assert torch.allclose(padded[1], alone[0], atol=1e-5)


def test_load_binary_jsonl_reads_text_and_label(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text(
        json.dumps({"text": "Rain causes floods.", "label": 1}) + "\n"
        + json.dumps({"text": "The bus was late.", "label": 0}) + "\n",
        encoding="utf-8",
    )
    rows = load_binary_jsonl(p)
    assert rows[0] == (["Rain", "causes", "floods", "."], 1)
    assert rows[1][1] == 0


def test_gold_test_schema_and_class_balance():
    with open(ROOT / "data/processed/gold_test.json", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data) == 90
    texts = [ex["text"] for ex in data]
    assert len(set(texts)) == len(texts)
    for ex in data:
        assert set(ex) == {"text", "relations"}
        for pair in ex["relations"]:
            assert len(pair) == 2 and all(isinstance(x, str) and x for x in pair)
    negatives = sum(1 for ex in data if not ex["relations"])
    assert 0.35 <= negatives / len(data) <= 0.40
