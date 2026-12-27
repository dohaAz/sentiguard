import pytest

from src.models.train import build_model, select_lots

# Petits paramètres : le test doit s'exécuter en une fraction de seconde.
PARAMS = {
    "tfidf": {"ngram_range": [1, 2], "min_df": 1, "max_features": 1000},
    "logreg": {"C": 1.0},
    "svm": {"C": 1.0},
}
TEXTES = ["excellent film"] * 6 + ["film nul"] * 6
LABELS = [1] * 6 + [0] * 6


@pytest.fixture(params=["logreg", "svm"])
def model(request):
    # Un modèle entraîné sur 12 phrases, une fois pour logreg, une fois pour svm.
    return build_model(request.param, PARAMS).fit(TEXTES, LABELS)


def test_cumulative():
    assert select_lots(3, "cumulative", 2) == [1, 2, 3]


def test_fenetre():
    assert select_lots(3, "window", 2) == [2, 3]


def test_fenetre_premier_lot():
    assert select_lots(1, "window", 2) == [1]


def test_classes_0_et_1(model):
    assert list(model.classes_) == [0, 1]


def test_proba_du_positif(model):
    proba = model.predict_proba(["excellent film", "film nul"])[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
    assert proba[0] > proba[1]


def test_texte_brut_avec_html(model):
    assert len(model.predict(["<br />Un film <b>excellent</b> !"])) == 1


def test_memes_longueurs(model):
    textes = ["a", "b", "c"]
    assert len(model.predict(textes)) == len(model.predict_proba(textes)) == 3