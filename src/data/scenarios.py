"""Lots de scénario.

- Lot corrompu : données fausses (textes vides, labels invalides, doublons,
  fuites vers le test fixe). Doit être bloqué par la validation Pandera.
- Lot de dérive : données valides mais différentes de l'entraînement
  (covariate shift : minuscules, sans accents, fautes de frappe ;
  label shift : majorité d'avis négatifs). Passe la validation ;
  doit être détecté par le test prequential.

Usage : python -m src.data.scenarios
"""

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

OUT = Path("data/scenarios")
CORRUPT_LOT_ID = 98
DRIFT_LOT_ID = 99


def corrupt(lot, test_texts, rate, seed):
    """Copie du lot avec 4 défauts, chacun sur `rate` des lignes (rate <= 0.2) :
    textes vides, labels invalides, doublons, textes copiés du test fixe."""
    rng = np.random.default_rng(seed)
    df = lot.copy().reset_index(drop=True)
    n = int(len(df) * rate)
    idx = rng.permutation(len(df))
    vides, labels, doublons, sources, fuites = (
        idx[i * n : (i + 1) * n] for i in range(5)
    )
    df.loc[vides, "text"] = "   "
    df.loc[labels, "label"] = 2
    df.loc[doublons, "text"] = df.loc[sources, "text"].to_numpy()
    df.loc[fuites, "text"] = rng.choice(test_texts, size=n)
    df["lot_id"] = CORRUPT_LOT_ID
    return df


def strip_accents(text):
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def add_typos(text, rate, rng):
    """Inverse deux lettres voisines dans une fraction `rate` des mots."""
    words = text.split()
    for i, w in enumerate(words):
        if len(w) > 3 and rng.random() < rate:
            j = rng.integers(len(w) - 1)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def drift(reserve, size, neg_ratio, typo_rate, holdout_ratio, seed):
    """Lot valide mais dérivé : label shift (proportion `neg_ratio` de négatifs)
    + covariate shift (minuscules, sans accents, fautes de frappe)."""
    rng = np.random.default_rng(seed)
    n_neg = int(size * neg_ratio)
    neg = reserve[reserve["label"] == 0].sample(n_neg, random_state=seed)
    pos = reserve[reserve["label"] == 1].sample(size - n_neg, random_state=seed)
    df = pd.concat([neg, pos]).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["text"] = [
        add_typos(strip_accents(t.lower()), typo_rate, rng) for t in df["text"]
    ]
    tr, ho = train_test_split(
        df, test_size=holdout_ratio, stratify=df["label"], random_state=seed
    )
    out = pd.concat([tr.assign(part="train"), ho.assign(part="holdout")])
    return out.assign(lot_id=DRIFT_LOT_ID)[["text", "label", "part", "lot_id"]]


def main():
    with open("params.yaml") as f:
        p = yaml.safe_load(f)
    s = p["scenarios"]

    lot = pd.read_parquet("data/lots/lot_01.parquet")
    test_texts = pd.read_parquet("data/test_fixe.parquet")["text"].tolist()
    reserve = pd.read_parquet("data/reserve.parquet")
    OUT.mkdir(parents=True, exist_ok=True)

    c = corrupt(lot, test_texts, s["corrupt_rate"], s["seed"])
    c.to_parquet(OUT / "lot_corrompu.parquet", index=False)

    d = drift(
        reserve,
        s["drift_size"],
        s["drift_neg_ratio"],
        s["drift_typo_rate"],
        p["data"]["holdout_ratio"],
        s["seed"],
    )
    d.to_parquet(OUT / "lot_derive.parquet", index=False)

    print(f"Lot corrompu : {len(c)} lignes -> {OUT / 'lot_corrompu.parquet'}")
    print(
        f"Lot de dérive : {len(d)} lignes, {(d['label'] == 0).mean():.0%} négatifs "
        f"-> {OUT / 'lot_derive.parquet'}"
    )


if __name__ == "__main__":
    main()
