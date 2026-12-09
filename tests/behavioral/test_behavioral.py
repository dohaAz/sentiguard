import json

import pytest

from api.model import DummyModel
from src.evaluation.behavioral import CHECKS, evaluate, load_cases, main


@pytest.mark.parametrize("category", CHECKS)
def test_jeu_de_phrases_suffisant(category):
    assert len(load_cases(category)) >= 5


def test_format_des_cas():
    assert all(c["label"] in (0, 1) for c in load_cases("negation"))
    assert all(c["direction"] in ("up", "down") for c in load_cases("direction"))
    assert all(len(c["fills"]) >= 2 for c in load_cases("invariance"))
    assert all(c["variants"] for c in load_cases("robustesse"))


class ConstantModel:
    """Répond toujours 'positif' avec la même probabilité."""

    name = "constant"

    def predict(self, texts):
        return [1] * len(texts), [0.7] * len(texts)


class InverseModel:
    """Toujours le mauvais label sur la négation : sert à vérifier le 0 %."""

    name = "inverse"

    def __init__(self):
        self.truth = {c["text"]: c["label"] for c in load_cases("negation")}

    def predict(self, texts):
        labels = [1 - self.truth.get(t, 1) for t in texts]
        return labels, [float(label) for label in labels]


def test_negation_modele_constant():
    cases = load_cases("negation")
    attendu = sum(c["label"] == 1 for c in cases) / len(cases)
    assert evaluate(ConstantModel())["pass_rate"]["negation"] == round(attendu, 4)


def test_negation_modele_toujours_faux():
    assert evaluate(InverseModel())["pass_rate"]["negation"] == 0.0


def test_rapport_bien_forme():
    r = evaluate(DummyModel())
    assert set(r["pass_rate"]) == set(CHECKS)
    assert all(0 <= v <= 1 for v in r["pass_rate"].values())
    assert 0 <= r["global"] <= 1


def test_cli_ecrit_le_json(tmp_path):
    out = tmp_path / "behavioral.json"
    main(["--out", str(out)])
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["model"] == "dummy-keywords"
    assert set(r["pass_rate"]) == set(CHECKS)
