import torch

from src.tagger import CausalTagger, MultiHeadSelfAttention, attention_map, load_checkpoint
from src.train_tagger import train

VOCAB = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, "c": 4}


def _mask(lengths, t):
    return torch.arange(t)[None, :] >= torch.tensor(lengths)[:, None]


def test_output_and_weight_shapes():
    att = MultiHeadSelfAttention(16, 4).eval()
    x = torch.randn(3, 5, 16)
    out, w = att(x, _mask([5, 3, 2], 5), return_weights=True)
    assert out.shape == (3, 5, 16)
    assert w.shape == (3, 4, 5, 5)
    assert att(x, _mask([5, 3, 2], 5)).shape == (3, 5, 16)


def test_weights_sum_to_one_over_real_tokens():
    att = MultiHeadSelfAttention(16, 2).eval()
    x = torch.randn(2, 6, 16)
    _, w = att(x, _mask([6, 3], 6), return_weights=True)
    assert torch.allclose(w.sum(-1), torch.ones(2, 2, 6), atol=1e-6)


def test_mask_zeroes_attention_on_padding():
    att = MultiHeadSelfAttention(16, 2).eval()
    x = torch.randn(2, 6, 16)
    _, w = att(x, _mask([6, 3], 6), return_weights=True)
    assert torch.all(w[1, :, :, 3:] == 0)  # no query attends to padded keys
    assert torch.all(w[0] > 0)             # the unpadded sequence attends everywhere


def test_padding_content_does_not_change_real_outputs():
    att = MultiHeadSelfAttention(16, 2).eval()
    x = torch.randn(1, 6, 16)
    y = x.clone()
    y[:, 3:] = torch.randn(1, 3, 16) * 100  # different garbage at padded positions
    m = _mask([3], 6)
    assert torch.allclose(att(x, m)[:, :3], att(y, m)[:, :3], atol=1e-5)


def test_indivisible_heads_rejected():
    try:
        MultiHeadSelfAttention(10, 4)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_tagger_with_and_without_attention():
    ids, lengths = torch.tensor([[2, 3, 4], [2, 0, 0]]), torch.tensor([3, 1])
    on = CausalTagger(len(VOCAB), emb_dim=8, hidden=8, heads=2, attention=True).eval()
    off = CausalTagger(len(VOCAB), emb_dim=8, hidden=8, heads=2, attention=False).eval()
    assert on(ids, lengths).shape == off(ids, lengths).shape == (2, 3, 5)
    _, w_on = on(ids, lengths, return_attention=True)
    _, w_off = off(ids, lengths, return_attention=True)
    assert w_on.shape == (2, 2, 3, 3) and w_off is None
    assert not hasattr(off, "attn")
    assert sum(p.numel() for p in on.parameters()) > sum(p.numel() for p in off.parameters())


def test_attention_map_and_checkpoint_roundtrip(tmp_path):
    model = CausalTagger(len(VOCAB), emb_dim=8, hidden=8, heads=2, attention=True)
    path = tmp_path / "m.pt"
    torch.save({"state_dict": model.state_dict(), "vocab": VOCAB,
                "config": {"emb_dim": 8, "hidden": 8, "heads": 2, "dropout": 0.2, "attention": True}}, path)
    loaded, vocab = load_checkpoint(path)
    tokens, w = attention_map(loaded, vocab, "a b c")
    assert tokens == ["a", "b", "c"] and w.shape == (2, 3, 3)


def test_old_checkpoint_without_attention_key_loads_with_attention(tmp_path):
    model = CausalTagger(len(VOCAB), emb_dim=8, hidden=8, heads=2)
    path = tmp_path / "old.pt"
    torch.save({"state_dict": model.state_dict(), "vocab": VOCAB,
                "config": {"emb_dim": 8, "hidden": 8, "heads": 2, "dropout": 0.2}}, path)
    assert load_checkpoint(path)[0].use_attention


def test_train_flag_controls_architecture(tmp_path):
    import json
    rows = [{"text": f"Heat wave {i} causes stress {i}.", "cause": f"Heat wave {i}",
             "effect": f"stress {i}", "trigger": "causes"} for i in range(60)]
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    train(data, tmp_path / "off.pt", epochs=1, attention=False)
    train(data, tmp_path / "on.pt", epochs=1, attention=True)
    assert not load_checkpoint(tmp_path / "off.pt")[0].use_attention
    assert load_checkpoint(tmp_path / "on.pt")[0].use_attention
