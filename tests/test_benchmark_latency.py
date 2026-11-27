from scripts.benchmark_latency import _sentences, _stats


def test_sentences_cycles_to_requested_length(tmp_path):
    data = tmp_path / "gold.json"
    data.write_text('[{"text": "a"}, {"text": "b"}, {"text": "c"}]', encoding="utf-8")
    out = _sentences(str(data), 7)
    assert len(out) == 7
    assert out == ["a", "b", "c", "a", "b", "c", "a"]


def test_stats_reports_expected_fields():
    times = [0.01, 0.02, 0.03, 0.04]
    result = _stats(times)
    assert result["n"] == 4
    assert result["min_ms"] == 10.0
    assert result["max_ms"] == 40.0
    assert result["median_ms"] == 25.0
    assert result["throughput_sentences_per_sec"] == 4 / sum(times)


def test_stats_p95_is_within_range():
    times = [0.001] * 19 + [1.0]
    result = _stats(times)
    assert result["min_ms"] <= result["p95_ms"] <= result["max_ms"]
