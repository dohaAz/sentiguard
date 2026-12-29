from src.evaluation import behavioral
from src.evaluation.adapters import SklearnAdapter
from src.models.train import build_model

PARAMS = {
    "tfidf": {"ngram_range": [1, 2], "min_df": 1, "max_features": 1000},
    "logreg": {"C": 1.0},
    "svm": {"C": 1.0},
}
TEXTES = ["excellent film"] * 6 + ["film nul"] * 6
LABELS = [1] * 6 + [0] * 6


def make_adapter():
    pipe = build_model("logreg", PARAMS).fit(TEXTES, LABELS)
    return SklearnAdapter(pipe, "toy")


def test_forme_du_contrat():
    labels, probas = make_adapter().predict(["excellent film", "film nul"])
    assert isinstance(labels, list) and isinstance(probas, list)
    assert labels == [1, 0]
    assert all(0.0 <= p <= 1.0 for p in probas)


def test_compatible_avec_les_tests_comportementaux():
    # Preuve d'intégration : la fonction de Doha accepte notre adaptateur.
    report = behavioral.evaluate(make_adapter())
    assert report["model"] == "toy"
    assert 0.0 <= report["global"] <= 1.0
