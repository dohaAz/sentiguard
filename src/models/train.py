import argparse
import itertools
import os
import subprocess
import time

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from src.data.preprocess import PREPROCESS_VERSION, clean_texts


def select_lots(lot, strategy, window_size):
    """Numéros des lots utilisés pour entraîner, selon la stratégie."""
    if strategy == "cumulative":
        return list(range(1, lot + 1))
    return list(range(max(1, lot - window_size + 1), lot + 1))


def load_train(lot, strategy, window_size):
    frames = [
        pd.read_parquet(f"data/lots/lot_{i:02d}.parquet")
        for i in select_lots(lot, strategy, window_size)
    ]
    df = pd.concat(frames)
    return df[df["part"] == "train"]


def load_holdout(lot):
    df = pd.read_parquet(f"data/lots/lot_{lot:02d}.parquet")
    return df[df["part"] == "holdout"]


def build_model(name, params):
    """Pipeline unique : texte brut en entrée, nettoyage inclus (contrat)."""
    tfidf = params["tfidf"]
    vec = TfidfVectorizer(
        ngram_range=tuple(tfidf["ngram_range"]),
        min_df=tfidf["min_df"],
        max_features=tfidf["max_features"],
    )
    if name == "logreg":
        clf = LogisticRegression(C=params["logreg"]["C"], max_iter=1000)
    else:
        clf = CalibratedClassifierCV(LinearSVC(C=params["svm"]["C"]), cv=3)
    return Pipeline(
        [
            ("clean", FunctionTransformer(clean_texts, validate=False)),
            ("tfidf", vec),
            ("clf", clf),
        ]
    )


def git_commit():
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "inconnu"
    return out.strip()


def dvc_lots_hash():
    try:
        with open("dvc.lock") as f:
            outs = yaml.safe_load(f)["stages"]["split"]["outs"]
    except (FileNotFoundError, KeyError):
        return "inconnu"
    return next(
        (o.get("md5", "inconnu") for o in outs if o["path"] == "data/lots"), "inconnu"
    )


def log_pipeline(pipe):
    info = mlflow.sklearn.log_model(
        pipe, name="model", serialization_format="cloudpickle"
    )
    mlflow.set_tag("model_uri", info.model_uri)


def train_one(lot, model_name, strategy, params):
    train = load_train(lot, strategy, params["window_size"])
    holdout = load_holdout(lot)
    pipe = build_model(model_name, params)
    nom = f"{model_name}-{strategy}-lot{lot:02d}"

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "sentiguard"))
    with mlflow.start_run(run_name=nom):
        mlflow.set_tags(
            {
                "nom": nom,
                "lot": str(lot),
                "strategie": strategy,
                "famille": "tfidf",
                "modele": model_name,
                "git_commit": git_commit(),
                "dvc_lots_md5": dvc_lots_hash(),
                "preprocess_version": PREPROCESS_VERSION,
            }
        )
        mlflow.log_params(
            {
                "modele": model_name,
                "strategie": strategy,
                "lot": lot,
                "window_size": params["window_size"],
                **{f"tfidf_{k}": v for k, v in params["tfidf"].items()},
            }
        )
        start = time.time()
        pipe.fit(train["text"].tolist(), train["label"].tolist())
        fit_seconds = time.time() - start

        pred = pipe.predict(holdout["text"].tolist())
        f1 = f1_score(holdout["label"], pred, average="macro")
        mlflow.log_metrics(
            {"n_train": len(train), "fit_seconds": fit_seconds, "quick_f1_holdout": f1}
        )
        log_pipeline(pipe)
    print(
        f"{nom:28s} {len(train):6d} avis  F1 holdout = {f1:.3f}  ({fit_seconds:.0f} s)"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lot", type=int, required=True)
    ap.add_argument("--model", choices=["logreg", "svm", "all"], default="all")
    ap.add_argument(
        "--strategy", choices=["cumulative", "window", "all"], default="all"
    )
    a = ap.parse_args()

    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"]
    models = ["logreg", "svm"] if a.model == "all" else [a.model]
    strategies = ["cumulative", "window"] if a.strategy == "all" else [a.strategy]
    for model_name, strategy in itertools.product(models, strategies):
        train_one(a.lot, model_name, strategy, params)


if __name__ == "__main__":
    main()
