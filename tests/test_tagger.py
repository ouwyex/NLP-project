import json

import torch

from src.tagger import CausalTagger, build_vocab, load_checkpoint, predict_tags
from src.train_tagger import collate, load_examples, span_f1, train


def _write_rows(path, n=120):
    rows = []
    for i in range(n):
        if i % 5 == 0:
            rows.append({"text": f"The shop opened early on day {i}.", "cause": None,
                         "effect": None, "trigger": None})
        else:
            rows.append({"text": f"Heat wave {i} causes stress {i}.", "cause": f"Heat wave {i}",
                         "effect": f"stress {i}", "trigger": "causes"})
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_model_output_shape_and_padding_mask():
    vocab = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}
    model = CausalTagger(len(vocab), emb_dim=8, hidden=8, heads=2)
    ids = torch.tensor([[2, 3, 0], [2, 0, 0]])
    out = model(ids, torch.tensor([2, 1]))
    assert out.shape == (2, 2, 5)  # trimmed to max length in batch, not padded to 3


def test_load_examples_drops_nothing_for_aligned_rows(tmp_path):
    p = tmp_path / "d.jsonl"
    _write_rows(p)
    train_ex, dev_ex, test_ex, skipped = load_examples(p)
    assert skipped == 0 and len(train_ex) + len(dev_ex) + len(test_ex) == 120
    assert len(dev_ex) > 0


def test_collate_pads_labels_with_ignore_index(tmp_path):
    p = tmp_path / "d.jsonl"
    _write_rows(p)
    train_ex, _, _, _ = load_examples(p)
    vocab = build_vocab([t for t, _, _ in train_ex])
    ids, lengths, labels = collate(train_ex[:4], vocab)
    assert ids.shape == labels.shape
    assert (labels[ids == 0] == -100).all()


def test_train_save_load_predict(tmp_path):
    data = tmp_path / "d.jsonl"
    _write_rows(data)
    out = tmp_path / "tagger.pt"
    summary = train(str(data), str(out), epochs=2, batch_size=16, metrics_out=tmp_path / "m.json")
    assert out.exists() and summary["best_epoch"] in (1, 2)
    model, vocab = load_checkpoint(out)
    tokens, tags = predict_tags(model, vocab, "Heat wave 7 causes stress 7.")
    assert len(tokens) == len(tags) > 0
    assert json.loads((tmp_path / "m.json").read_text())["epochs"] == 2


def test_span_f1_perfect_when_predictions_match_gold(tmp_path):
    p = tmp_path / "d.jsonl"
    _write_rows(p)
    train_ex, _, _, _ = load_examples(p)
    vocab = build_vocab([t for t, _, _ in train_ex])

    class Oracle(torch.nn.Module):
        def forward(self, ids, lengths):
            logits = torch.zeros(ids.shape[0], ids.shape[1], 5)
            for i, (tokens, tag_ids, _) in enumerate(train_ex[:ids.shape[0]]):
                for j, t in enumerate(tag_ids):
                    logits[i, j, t] = 1.0
            return logits

    res = span_f1(Oracle(), vocab, train_ex[:16])
    assert res["f1"] == 1.0 and res["fp"] == 0
