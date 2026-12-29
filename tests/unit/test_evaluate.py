import json

import pandas as pd

from src.evaluation.adapters import SklearnAdapter
from src.evaluation.evaluate import compute_metrics, evaluate_model, write_report
from src.models.train import build_model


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


PARAMS = {
    "tfidf": {"ngram_range": [1, 2], "min_df": 1, "max_features": 1000},
    "logreg": {"C": 1.0},
    "svm": {"C": 1.0},
}


def make_adapter():
    textes = ["excellent film"] * 6 + ["film nul"] * 6
    labels = [1] * 6 + [0] * 6
    return SklearnAdapter(build_model("logreg", PARAMS).fit(textes, labels), "toy")


def test_rapport_complet():
    test_df = pd.DataFrame({"text": ["excellent film", "film nul"], "label": [1, 0]})
    holdout_df = pd.DataFrame(
        {"text": ["excellent film", "film nul", "film nul"], "label": [1, 0, 0]}
    )
    report = evaluate_model(make_adapter(), test_df, holdout_df)
    assert report["nom"] == "toy"
    assert report["test_fixe"]["n"] == 2
    assert report["holdout"]["n"] == 3
    assert set(report["comportemental"]["pass_rate"]) == {
        "negation",
        "invariance",
        "direction",
        "robustesse",
    }


def test_ecriture_du_rapport(tmp_path):
    report = {"nom": "m", "lot_evalue": 3}
    out = write_report(report, tmp_path)
    assert out.name == "m_sur-lot03.json"
    assert json.loads(out.read_text(encoding="utf-8")) == report
