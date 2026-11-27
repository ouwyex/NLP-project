from src.nli import NEUTRAL, ENTRY, CONTRADICTION, verify, verify_chain


def test_entailment_on_high_overlap():
    claim = "Drought directly causes crop failure."
    evidence = ["Severe drought caused widespread crop failure across the region."]
    result = verify(claim, evidence)
    assert result.label == ENTRY
    assert result.score >= 0.5
    assert "drought" in result.shared_words and "crop" in result.shared_words


def test_neutral_on_low_overlap():
    claim = "Drought directly causes crop failure."
    evidence = ["The stock market rallied on Tuesday after the earnings report."]
    result = verify(claim, evidence)
    assert result.label == NEUTRAL
    assert result.score < 0.5


def test_contradiction_on_negation_mismatch():
    claim = "Drought directly causes crop failure."
    evidence = ["Drought does not cause crop failure in irrigated farmland."]
    result = verify(claim, evidence)
    assert result.label == CONTRADICTION


def test_empty_claim_is_neutral():
    result = verify("", ["Drought caused crop failure."])
    assert result.label == NEUTRAL
    assert result.score == 0.0


def test_verify_chain_direct():
    chain = {
        "path": ["drought", "crop failure"],
        "evidence": [["Drought caused crop failure across the valley."]],
    }
    result = verify_chain(chain)
    assert result.label == ENTRY


def test_verify_chain_multi_hop():
    chain = {
        "path": ["drought", "crop failure", "price rise"],
        "evidence": [
            ["Drought caused crop failure."],
            ["Crop failure led to a sharp price rise."],
        ],
    }
    result = verify_chain(chain)
    assert result.label == ENTRY


def test_verify_chain_unsupported_claim_is_not_entailed():
    chain = {
        "path": ["drought", "stock prices"],
        "evidence": [["The weather was unusually dry this spring."]],
    }
    result = verify_chain(chain)
    assert result.label != ENTRY
