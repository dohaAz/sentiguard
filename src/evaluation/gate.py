import argparse
import json
import sys
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient

from src.evaluation.evaluate import (
    MODEL_NAME,
    evaluate_champion,
    evaluate_run,
    find_candidates,
    init_tracking,
    write_report,
)


def check_candidate(rep, cfg, champion=None):
    """Raisons de refus d'un candidat (liste vide = éligible)."""
    raisons = []
    f1 = rep["holdout"]["f1_macro"]
    if f1 < cfg["f1_min"]:
        raisons.append(f"F1 holdout {f1:.3f} < seuil {cfg['f1_min']}")
    taux = rep["comportemental"]["pass_rate"]
    for famille, minimum in cfg["behavioral_min"].items():
        if taux[famille] < minimum:
            raisons.append(f"comportemental {famille} {taux[famille]:.2f} < {minimum}")
    if champion is not None:
        gain = f1 - champion["holdout"]["f1_macro"]
        if gain < cfg["margin"]:
            raisons.append(f"gain holdout {gain:+.3f} < marge {cfg['margin']}")
        perte = champion["test_fixe"]["f1_macro"] - rep["test_fixe"]["f1_macro"]
        if perte > cfg["max_test_regression"]:
            raisons.append(
                f"régression test fixe {perte:.3f} > {cfg['max_test_regression']}"
            )
    return raisons


def decide(candidates, champion, cfg):
    """Décision pure (sans MLflow ni fichiers) : promote ou keep."""
    detail, eligibles = {}, []
    for rep in candidates:
        detail[rep["nom"]] = check_candidate(rep, cfg, champion)
        if not detail[rep["nom"]]:
            eligibles.append(rep)
    if not eligibles:
        return {"decision": "keep", "winner": None, "detail": detail}
    winner = max(eligibles, key=lambda r: r["holdout"]["f1_macro"])
    return {"decision": "promote", "winner": winner["nom"], "detail": detail}


def register_winner(rep, local_promote=False):
    """Enregistre le gagnant sous `sentiguard` avec l'alias `challenger` (contrat).
    L'alias `champion` est posé par le CD de Doha, sauf en démo locale."""
    client = MlflowClient()
    mv = mlflow.register_model(model_uri=rep["model_uri"], name=MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, "challenger", mv.version)
    tags = {
        "nom": rep["nom"],
        "lot": rep["lot_entrainement"],
        "strategie": rep["strategie"],
        "famille": rep["famille"],
        "run_id": rep["run_id"],
        "f1_holdout": round(rep["holdout"]["f1_macro"], 4),
    }
    for cle, valeur in tags.items():
        client.set_model_version_tag(MODEL_NAME, mv.version, cle, str(valeur))
    if local_promote:
        client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    return mv.version


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lot", type=int, required=True)
    ap.add_argument(
        "--local-promote",
        action="store_true",
        help="démo locale : pose aussi `champion`",
    )
    ap.add_argument(
        "--strict", action="store_true", help="code de sortie 1 si aucune promotion"
    )
    a = ap.parse_args()

    with open("params.yaml") as f:
        cfg = yaml.safe_load(f)["gate"]
    init_tracking()

    runs = find_candidates(a.lot)
    if not runs:
        raise SystemExit(
            f"Aucun candidat pour le lot {a.lot} : lancez d'abord train.py."
        )
    candidates = [evaluate_run(run, lot=a.lot) for run in runs]
    for rep in candidates:
        write_report(rep)
    champion = evaluate_champion(a.lot)
    result = decide(candidates, champion, cfg)

    if champion:
        print(
            f"Champion : {champion['nom']} (holdout F1 {champion['holdout']['f1_macro']:.3f})"
        )
    else:
        print("Pas encore de champion.")
    for rep in candidates:
        raisons = result["detail"][rep["nom"]]
        statut = "OK" if not raisons else "refusé : " + " ; ".join(raisons)
        print(
            f"  {rep['nom']:28s} F1 holdout {rep['holdout']['f1_macro']:.3f}  {statut}"
        )

    if result["decision"] == "promote":
        winner = next(r for r in candidates if r["nom"] == result["winner"])
        result["version"] = register_winner(winner, a.local_promote)
    result["lot"] = a.lot
    result["champion_avant"] = champion["nom"] if champion else None
    print(f"Décision : {result['decision']}  gagnant : {result['winner']}")

    out = Path("reports/gate") / f"gate_lot{a.lot:02d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if a.strict and result["decision"] != "promote":
        sys.exit(1)


if __name__ == "__main__":
    main()
