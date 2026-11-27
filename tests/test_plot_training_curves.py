from scripts.plot_training_curves import per_class_prf


def test_per_class_prf_perfect_classifier():
    cm = {"tp": 10, "fp": 0, "fn": 0, "tn": 10}
    result = per_class_prf(cm)
    assert result["accuracy"] == 1.0
    assert result["per_class"]["causal"]["f1"] == 1.0
    assert result["per_class"]["not_causal"]["f1"] == 1.0


def test_per_class_prf_negative_class_swaps_roles():
    """A classifier that always predicts the positive class has recall_neg = 0."""
    cm = {"tp": 8, "fp": 2, "fn": 0, "tn": 0}
    result = per_class_prf(cm)
    not_causal = result["per_class"]["not_causal"]
    assert not_causal["recall"] == 0.0
    assert not_causal["precision"] == 0.0
    causal = result["per_class"]["causal"]
    assert causal["recall"] == 1.0


def test_per_class_prf_macro_f1_averages_both_classes():
    cm = {"tp": 9, "fp": 1, "fn": 1, "tn": 9}
    result = per_class_prf(cm)
    expected_macro = (result["per_class"]["causal"]["f1"] + result["per_class"]["not_causal"]["f1"]) / 2
    assert result["macro_f1"] == expected_macro


def test_per_class_prf_empty_confusion_matrix_is_zero():
    cm = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    result = per_class_prf(cm)
    assert result["accuracy"] == 0.0
    assert result["per_class"]["causal"]["f1"] == 0.0
