import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.evaluation import behavioral
from src.evaluation.adapters import load_adapter, load_model

MODEL_NAME = "sentiguard"


def compute_metrics(y_true, proba):
    """Métriques d'un modèle, à partir des vraies étiquettes et des
    probabilités du positif. C'est la règle de mesure commune à tous les modèles."""
    y_true = np.asarray(y_true)
    # Règle du contrat : label = (proba >= 0.5), identique pour TF-IDF et transformer.
    y_pred = (np.asarray(proba) >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    n = len(y_true)
    accuracy = float((y_pred == y_true).mean())
    return {
        "n": int(n),
        "accuracy": accuracy,
        # F1 macro : moyenne des F1 des deux classes (décision du gate).
        "f1_macro": float(f1.mean()),
        "f1_negatif": float(f1[0]),
        "f1_positif": float(f1[1]),
        "precision_positif": float(precision[1]),
        "rappel_positif": float(recall[1]),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        # Incertitude : écart-type approximatif d'une proportion.
        "std_err_accuracy": float(np.sqrt(accuracy * (1 - accuracy) / n)),
    }


def evaluate_model(model, test_df, holdout_df):
    """Rapport d'un modèle (interface SentimentModel) : test fixe, holdout du lot
    et tests comportementaux. Pur calcul : aucun accès au disque ni à MLflow."""
    report = {"nom": model.name}
    for cle, df in (("test_fixe", test_df), ("holdout", holdout_df)):
        _, probas = model.predict(df["text"].tolist())
        report[cle] = compute_metrics(df["label"].tolist(), probas)
    report["comportemental"] = behavioral.evaluate(model)
    return report


def init_tracking():
    """Même serveur MLflow que train.py (variable d'environnement, sinon base locale)."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))


def load_eval_data(lot, data_dir="data"):
    """Test fixe + holdout du lot : jamais utilisés pour entraîner."""
    test_df = pd.read_parquet(Path(data_dir) / "test_fixe.parquet")
    lot_df = pd.read_parquet(Path(data_dir) / "lots" / f"lot_{lot:02d}.parquet")
    return test_df, lot_df[lot_df["part"] == "holdout"]


def evaluate_run(run, lot=None, data_dir="data"):
    """Évalue le modèle d'un run sur le holdout du lot `lot` (par défaut : son lot)."""
    tags = run.data.tags
    lot_evalue = int(tags["lot"]) if lot is None else lot
    test_df, holdout_df = load_eval_data(lot_evalue, data_dir)
    report = evaluate_model(load_model(run), test_df, holdout_df)
    report.update(
        {
            "run_id": run.info.run_id,
            "lot_evalue": lot_evalue,
            "lot_entrainement": int(tags["lot"]),
            "strategie": tags.get("strategie"),
            "famille": tags.get("famille"),
            "model_uri": tags["model_uri"],
        }
    )
    return report


def find_candidates(lot):
    """Derniers runs (un par nom) de l'expérience pour ce lot."""
    exp = os.getenv("MLFLOW_EXPERIMENT", "sentiguard")
    runs = mlflow.search_runs(
        experiment_names=[exp],
        filter_string=f"tags.lot = '{lot}'",
        output_format="list",
    )
    latest = {}
    for run in runs:  # du plus récent au plus ancien : on garde le premier vu
        if "nom" in run.data.tags:
            latest.setdefault(run.data.tags["nom"], run)
    return list(latest.values())


def evaluate_champion(lot, data_dir="data"):
    """Rapport du champion du registre sur le même lot, ou None s'il n'y en a pas."""
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None
    tags = mv.tags
    model = load_adapter(
        f"models:/{MODEL_NAME}@champion",
        tags.get("famille", "tfidf"),
        tags.get("nom", f"champion-v{mv.version}"),
    )
    test_df, holdout_df = load_eval_data(lot, data_dir)
    report = evaluate_model(model, test_df, holdout_df)
    report.update({"lot_evalue": lot, "version": mv.version})
    return report


def write_report(report, out_dir="reports/eval"):
    """Écrit le rapport dans <out_dir>/<nom>_sur-lotNN.json et renvoie le chemin."""
    out = Path(out_dir) / f"{report['nom']}_sur-lot{report['lot_evalue']:02d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lot", type=int, required=True)
    ap.add_argument("--run-id", help="un seul run (sinon : tous les candidats du lot)")
    a = ap.parse_args()
    init_tracking()
    runs = [MlflowClient().get_run(a.run_id)] if a.run_id else find_candidates(a.lot)
    for run in runs:
        rep = evaluate_run(run, lot=a.lot)
        out = write_report(rep)
        print(
            f"{rep['nom']:28s} holdout F1={rep['holdout']['f1_macro']:.3f} "
            f"test F1={rep['test_fixe']['f1_macro']:.3f} "
            f"comportemental={rep['comportemental']['global']:.2f} -> {out}"
        )


if __name__ == "__main__":
    main()
