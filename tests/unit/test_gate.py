from src.evaluation.gate import decide

CFG = {
    "f1_min": 0.85,
    "margin": 0.01,
    "max_test_regression": 0.01,
    "behavioral_min": {
        "negation": 0.4,
        "invariance": 0.8,
        "direction": 0.8,
        "robustesse": 0.7,
    },
}


def rep(nom, f1_holdout, f1_test=0.90, negation=0.6):
    return {
        "nom": nom,
        "holdout": {"f1_macro": f1_holdout},
        "test_fixe": {"f1_macro": f1_test},
        "comportemental": {
            "pass_rate": {
                "negation": negation,
                "invariance": 1.0,
                "direction": 1.0,
                "robustesse": 0.9,
            }
        },
    }


def test_premier_champion_le_meilleur_eligible():
    r = decide([rep("a", 0.90), rep("b", 0.93)], None, CFG)
    assert r["decision"] == "promote" and r["winner"] == "b"


def test_sous_le_seuil_absolu():
    assert decide([rep("a", 0.80)], None, CFG)["decision"] == "keep"


def test_comportement_insuffisant():
    r = decide([rep("a", 0.93, negation=0.2)], None, CFG)
    assert r["decision"] == "keep"
    assert any("negation" in raison for raison in r["detail"]["a"])


def test_marge_sur_le_champion():
    champion = rep("champ", 0.90)
    assert decide([rep("a", 0.905)], champion, CFG)["decision"] == "keep"
    assert decide([rep("a", 0.915)], champion, CFG)["decision"] == "promote"


def test_regression_sur_le_test_fixe():
    champion = rep("champ", 0.90, f1_test=0.90)
    r = decide([rep("a", 0.93, f1_test=0.88)], champion, CFG)
    assert r["decision"] == "keep"
