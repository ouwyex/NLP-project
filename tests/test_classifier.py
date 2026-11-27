import json

import torch

from src.classifier import CausalClassifier, evaluate_examples, load_classifier, prf, train
from src.tagger import build_vocab


def _write(path, n=200):
    rows = []
    for i in range(n):
        if i % 5 == 0:
            rows.append({"text": f"The shop opened early on day {i}.", "cause": None,
                         "effect": None, "trigger": None})
        else:
            rows.append({"text": f"Heat wave {i} causes stress {i}.", "cause": f"Heat wave {i}",
                         "effect": f"stress {i}", "trigger": "causes"})
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_forward_shape_and_padding_ignored():
    m = CausalClassifier(10, emb_dim=8, hidden=8)
    ids = torch.tensor([[2, 3, 0], [4, 0, 0]])
    assert m(ids).shape == (2,)


def test_prf_handles_zero_division():
    assert prf(0, 0, 0) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert prf(2, 0, 0)["f1"] == 1.0


def test_train_save_load_and_metrics(tmp_path):
    data = tmp_path / "d.jsonl"
    _write(data)
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps([{"text": "Rain causes floods.", "relations": [["rain", "floods"]]},
                                {"text": "It was cold.", "relations": []}]), encoding="utf-8")
    out = tmp_path / "c.pt"
    summary = train(str(data), str(out), epochs=2, metrics_out=tmp_path / "m.json", gold=gold)
    assert out.exists()
    assert summary["gold"]["n"] == 2
    model, vocab = load_classifier(out)
    assert isinstance(model, CausalClassifier) and len(vocab) > 2
    assert json.loads((tmp_path / "m.json").read_text())["best_epoch"] in (1, 2)
