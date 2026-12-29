from src.evaluation.evaluate import compute_metrics


def test_modele_parfait():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["accuracy"] == 1.0
    assert m["f1_macro"] == 1.0
    assert m["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_modele_toujours_positif():
    # Il prédit "positif" partout : accuracy 50 %, mais F1 macro bien plus bas.
    m = compute_metrics([0, 0, 1, 1], [0.9, 0.9, 0.9, 0.9])
    assert m["accuracy"] == 0.5
    assert m["f1_negatif"] == 0.0
    assert m["f1_macro"] < m["accuracy"]


def test_seuil_a_0_5_compte_comme_positif():
    m = compute_metrics([1], [0.5])
    assert m["confusion"]["tp"] == 1
