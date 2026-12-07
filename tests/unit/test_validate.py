import pandas as pd

from src.data.validate import validate_df

V = {"min_rows": 2, "max_duplicate_rate": 0.0, "max_test_overlap_rate": 0.0}


def make(**over):
    df = pd.DataFrame(
        {
            "text": ["film excellent", "film nul"],
            "label": [1, 0],
            "lot_id": [1, 1],
            "part": ["train", "holdout"],
        }
    )
    for col, val in over.items():
        df[col] = val
    return df


def test_lot_valide():
    assert validate_df(make(), set(), V) == []


def test_label_invalide():
    assert validate_df(make(label=[1, 2]), set(), V)


def test_texte_vide():
    assert validate_df(make(text=["film excellent", "  "]), set(), V)


def test_fuite_avec_le_test():
    assert validate_df(make(), {"film nul"}, V)
