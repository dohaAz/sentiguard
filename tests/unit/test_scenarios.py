import numpy as np
import pandas as pd

from src.data.scenarios import add_typos, corrupt, drift, strip_accents
from src.data.validate import validate_df

V = {"min_rows": 50, "max_duplicate_rate": 0.02, "max_test_overlap_rate": 0.02}
TEST_TEXTS = [f"avis du jeu de test numéro {i}" for i in range(50)]


def make_lot(n=200):
    return pd.DataFrame(
        {
            "text": [f"avis numéro {i} sur un film" for i in range(n)],
            "label": [i % 2 for i in range(n)],
            "part": ["train"] * n,
            "lot_id": [1] * n,
        }
    )


def make_reserve(n=400):
    return pd.DataFrame(
        {
            "text": [f"Avis numéro {i} : un film très émouvant" for i in range(n)],
            "label": [i % 2 for i in range(n)],
        }
    )


def test_lot_source_valide():
    assert validate_df(make_lot(), set(TEST_TEXTS), V) == []


def test_lot_corrompu_bloque_par_la_validation():
    c = corrupt(make_lot(), TEST_TEXTS, 0.05, seed=0)
    assert validate_df(c, set(TEST_TEXTS), V)


def test_lot_corrompu_contient_les_defauts():
    c = corrupt(make_lot(), TEST_TEXTS, 0.05, seed=0)
    assert (c["label"] == 2).sum() == 10
    assert (c["text"].str.strip() == "").sum() == 10
    assert c["text"].isin(TEST_TEXTS).sum() == 10


def test_lot_de_derive_passe_la_validation():
    d = drift(make_reserve(), 200, 0.85, 0.15, 0.2, seed=0)
    assert validate_df(d, set(TEST_TEXTS), V) == []


def test_lot_de_derive_desequilibre():
    d = drift(make_reserve(), 200, 0.85, 0.15, 0.2, seed=0)
    assert (d["label"] == 0).sum() == 170
    assert set(d["part"]) == {"train", "holdout"}


def test_lot_de_derive_reproductible():
    a = drift(make_reserve(), 200, 0.85, 0.15, 0.2, seed=0)
    b = drift(make_reserve(), 200, 0.85, 0.15, 0.2, seed=0)
    assert a.equals(b)


def test_bruit_texte():
    rng = np.random.default_rng(0)
    assert strip_accents("Génial, très émouvant") == "Genial, tres emouvant"
    assert add_typos("un film magnifique", 0.0, rng) == "un film magnifique"
    bruite = add_typos("un film magnifique", 1.0, rng)
    assert bruite != "un film magnifique"
    assert sorted(bruite) == sorted("un film magnifique")
