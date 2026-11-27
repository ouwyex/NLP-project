from src.preprocess import parse
from src.extract import extract_relations
from src.pipeline import run


def pairs(text):
    return {(r.cause, r.effect) for r in extract_relations(parse(text))}


def test_active():
    assert ("drought", "crop failure") in pairs("Drought leads to crop failure.")


def test_active_clause():
    assert ("crop failure", "price rise") in pairs("Crop failure causes prices to rise.")


def test_passive():
    assert ("drought", "crop failure") in pairs("The crop failure was caused by drought.")


def test_because_of():
    assert ("crop failure", "price rise") in pairs("Prices rose because of the crop failure.")


def test_fronted_due_to():
    assert ("drought", "crop fail") in pairs("Due to drought, crops failed.")


def test_conjunction():
    assert pairs("Drought and war cause famine.") == {("drought", "famine"), ("war", "famine")}


def test_result_from():
    assert ("deforestation", "soil erosion") in pairs("Soil erosion results from deforestation.")


def test_multihop_answer():
    text = "Drought leads to crop failure. Crop failure causes prices to rise."
    out = run(text, "How does drought affect prices?")
    assert "indirectly" in out and "crop failure" in out


def test_no_link():
    assert "not found" in run("Rain causes floods.", "How does drought affect prices?")