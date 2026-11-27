import json
from types import SimpleNamespace

from scripts.generate_data import batch_specs, parse_items, run, BATCH_SIZE, N_NEG_PER_BATCH


def test_plan_is_300_sentences_with_20_percent_negatives():
    specs = batch_specs()
    assert len(specs) == 30
    assert len({k for k, _ in specs}) == 30  # unique cache keys
    assert N_NEG_PER_BATCH * 30 == 60  # 60 / 300 = 20%


def test_parse_accepts_causal_and_negative_and_strips_fences():
    raw = "```json\n" + json.dumps([
        {"text": "Drought leads to crop failure.", "cause": "Drought",
         "effect": "crop failure", "trigger": "leads to"},
        {"text": "The market opened after lunch.", "cause": None, "effect": None, "trigger": None},
    ]) + "\n```"
    items, errors = parse_items(raw)
    assert len(items) == 2 and errors == []


def test_parse_rejects_non_verbatim_and_partial_nulls():
    raw = json.dumps([
        {"text": "Drought leads to crop failure.", "cause": "heat", "effect": "crop failure", "trigger": "leads to"},
        {"text": "Rain fell.", "cause": "Rain", "effect": None, "trigger": "causes"},
        {"text": "Rain fell.", "cause": "rain", "effect": "rain", "trigger": "fell"},
    ])
    items, errors = parse_items(raw)
    assert items == []
    assert len(errors) == 3


def test_parse_reports_invalid_json():
    items, errors = parse_items("not json at all")
    assert items == [] and errors and errors[0].startswith("json")


class FakeClient:
    def __init__(self, text, input_tokens=100, output_tokens=50, stop_reason="end_turn"):
        self.calls = 0
        self.text = text
        self.usage = (input_tokens, output_tokens)
        self.stop_reason = stop_reason
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1]),
            stop_reason=self.stop_reason,
        )


def _batch_json(n=BATCH_SIZE, tag="s"):
    items = []
    for i in range(n):
        if i < n - N_NEG_PER_BATCH:
            items.append({"text": f"Heat {tag}{i} causes stress {tag}{i}.", "cause": f"Heat {tag}{i}",
                          "effect": f"stress {tag}{i}", "trigger": "causes"})
        else:
            items.append({"text": f"The shop opened {tag}{i} early.", "cause": None, "effect": None, "trigger": None})
    return json.dumps(items)


def test_dry_run_makes_no_calls(tmp_path):
    client = FakeClient(_batch_json())
    rc = run(limit=1, dry_run=True, cache_path=tmp_path / "c.jsonl", out_path=tmp_path / "o.jsonl",
             gold_path=tmp_path / "none.json", client=client)
    assert rc == 0 and client.calls == 0
    assert not (tmp_path / "c.jsonl").exists()


def test_cache_prevents_repeat_calls_and_output_written(tmp_path):
    cache, out, gold = tmp_path / "c.jsonl", tmp_path / "o.jsonl", tmp_path / "none.json"
    client = FakeClient(_batch_json())
    run(limit=1, cache_path=cache, out_path=out, gold_path=gold, client=client)
    assert client.calls == 1
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == BATCH_SIZE
    assert sum(r["cause"] is None for r in rows) == N_NEG_PER_BATCH

    client2 = FakeClient(_batch_json())
    run(limit=1, cache_path=cache, out_path=out, gold_path=gold, client=client2)
    assert client2.calls == 0  # served from cache


def test_budget_stops_before_next_call(tmp_path):
    client = FakeClient(_batch_json(), input_tokens=400, output_tokens=200)
    run(limit=3, budget=500, cache_path=tmp_path / "c.jsonl", out_path=tmp_path / "o.jsonl",
        gold_path=tmp_path / "none.json", client=client)
    assert client.calls == 1  # 600 spent after first call >= 500, so it stops


def test_gold_texts_and_duplicates_are_excluded(tmp_path):
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps([{"text": "Heat s0 causes stress s0.", "relations": []}]), encoding="utf-8")
    client = FakeClient(_batch_json())
    run(limit=1, cache_path=tmp_path / "c.jsonl", out_path=tmp_path / "o.jsonl", gold_path=gold, client=client)
    rows = [json.loads(l) for l in (tmp_path / "o.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["text"] != "Heat s0 causes stress s0." for r in rows)
    assert len(rows) == BATCH_SIZE - 1


def test_truncated_response_is_not_cached_as_ok(tmp_path):
    client = FakeClient(_batch_json(), stop_reason="max_tokens")
    run(limit=1, cache_path=tmp_path / "c.jsonl", out_path=tmp_path / "o.jsonl",
        gold_path=tmp_path / "none.json", client=client)
    rec = json.loads((tmp_path / "c.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["status"] == "invalid"
    assert not (tmp_path / "o.jsonl").read_text(encoding="utf-8").strip()
