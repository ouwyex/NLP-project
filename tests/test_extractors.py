import json

import pytest

from src.extractors import extract_pairs, MODES
from src.preprocess import parse
from src.train_tagger import train

TEXT = "Drought leads to crop failure. Crop failure causes prices to rise."


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    rows = []
    for i in range(120):
        if i % 4 == 0:
            rows.append({"text": f"The shop opened early on day {i}.", "cause": None,
                         "effect": None, "trigger": None})
        else:
            rows.append({"text": f"Heat wave {i} causes stress {i}.", "cause": f"Heat wave {i}",
                         "effect": f"stress {i}", "trigger": "causes"})
    data = d / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = d / "tagger.pt"
    train(str(data), str(out), epochs=1, batch_size=16)
    return out


def test_modes_are_declared():
    assert MODES == ("rules", "model", "tagger", "hybrid")


def test_rules_mode_matches_baseline(tiny_model):
    pairs = extract_pairs(parse(TEXT), "rules", tiny_model)
    assert ("drought", "crop failure") in pairs
    assert ("crop failure", "price rise") in pairs


def test_model_mode_returns_string_pairs(tiny_model):
    pairs = extract_pairs(parse(TEXT), "model", tiny_model)
    assert isinstance(pairs, set)
    assert all(isinstance(c, str) and isinstance(e, str) and c != e for c, e in pairs)


def test_hybrid_is_superset_of_rules_on_rule_sentences(tiny_model):
    doc = parse(TEXT)
    rules = extract_pairs(doc, "rules", tiny_model)
    hybrid = extract_pairs(doc, "hybrid", tiny_model)
    assert rules <= hybrid


def test_unknown_mode_raises(tiny_model):
    with pytest.raises(ValueError):
        extract_pairs(parse(TEXT), "magic", tiny_model)
