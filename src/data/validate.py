import argparse
import sys

import pandas as pd
import yaml
from pandera.errors import SchemaErrors

try:
    import pandera.pandas as pa
except ImportError:  # anciennes versions de Pandera
    import pandera as pa

SCHEMA = pa.DataFrameSchema(
    {
        "text": pa.Column(
            str,
            pa.Check(lambda s: s.str.strip().str.len() > 0, error="texte vide"),
            nullable=False,
        ),
        "label": pa.Column(int, pa.Check.isin([0, 1])),
        "lot_id": pa.Column(int),
        "part": pa.Column(str, pa.Check.isin(["train", "holdout"])),
    },
    strict=True,
)


def validate_df(df, test_texts, v):
    """Renvoie la liste des erreurs (liste vide = lot valide)."""
    errors = []
    try:
        SCHEMA.validate(df, lazy=True)
    except SchemaErrors as e:
        cases = e.failure_cases[["column", "check", "failure_case"]].head(5)
        errors.append(f"schéma invalide ({len(e.failure_cases)} violations) :\n{cases}")
        return errors

    if len(df) < v["min_rows"]:
        errors.append(f"lot trop petit : {len(df)} lignes (minimum {v['min_rows']})")

    dup_rate = df["text"].duplicated().mean()
    if dup_rate > v["max_duplicate_rate"]:
        errors.append(f"trop de doublons : {dup_rate:.2%}")

    overlap = df["text"].isin(test_texts).mean()
    if overlap > v["max_test_overlap_rate"]:
        errors.append(f"fuite avec le test fixe : {overlap:.2%} des textes y figurent")
    return errors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lot", type=int, help="numéro du lot (ex. 1)")
    ap.add_argument("--file", help="chemin direct d'un fichier à valider")
    a = ap.parse_args()

    with open("params.yaml") as f:
        v = yaml.safe_load(f)["validation"]
    path = a.file or f"data/lots/lot_{a.lot:02d}.parquet"
    df = pd.read_parquet(path)
    test_texts = set(pd.read_parquet("data/test_fixe.parquet")["text"])

    errors = validate_df(df, test_texts, v)
    if errors:
        print(f"ÉCHEC de la validation de {path}")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    print(f"OK : {path} est valide ({len(df)} lignes)")
