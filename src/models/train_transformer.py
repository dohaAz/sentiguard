"""Fine-tuning de DistilCamemBERT, enregistré dans MLflow (DagsHub).

Prévu pour Colab/Kaggle avec GPU. Usage :
    python -m src.models.train_transformer --lot 3 --strategy window [--dispatch]
"""

import argparse
import importlib.metadata
import math
import os
import subprocess
import time

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from src.models.transformer_model import SentimentTransformer

SAVE_DIR = "distilcamembert-model"

# Paquets nécessaires pour recharger et utiliser le modèle (et rien d'autre :
# sans cette liste, MLflow recopie tout l'environnement Colab).
MODEL_PACKAGES = ["mlflow", "torch", "transformers", "pandas", "sentencepiece", "protobuf"]


def model_requirements(packages=MODEL_PACKAGES):
    """Versions installées, sans suffixe local (2.14.1+cu130 -> 2.14.1)."""
    reqs = []
    for pkg in packages:
        try:
            version = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
        reqs.append(f"{pkg}=={version.split('+')[0]}")
    return reqs


def select_lots(lot, strategy, window_size):
    """Mêmes stratégies que les modèles TF-IDF."""
    if strategy == "cumulative":
        return list(range(1, lot + 1))
    return list(range(max(1, lot - window_size + 1), lot + 1))


def load_split(lot, strategy, window_size):
    frames = [
        pd.read_parquet(f"data/lots/lot_{i:02d}.parquet")
        for i in select_lots(lot, strategy, window_size)
    ]
    train = pd.concat(frames)
    current = pd.read_parquet(f"data/lots/lot_{lot:02d}.parquet")
    return train[train["part"] == "train"], current[current["part"] == "holdout"]


def batches_by_length(lengths, batch_size, rng, pool=50):
    """Mélange, puis regroupe des textes de longueur proche (moins de remplissage
    = calcul plus rapide). Chaque indice apparaît exactement une fois."""
    idx = rng.permutation(len(lengths))
    batches = []
    for start in range(0, len(idx), batch_size * pool):
        chunk = idx[start : start + batch_size * pool]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def fine_tune(texts, labels, p):
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    torch.manual_seed(p["seed"])
    rng = np.random.default_rng(p["seed"])

    tok = AutoTokenizer.from_pretrained(p["model_name"])
    ids = tok(texts, truncation=True, max_length=p["max_length"])["input_ids"]
    lengths = np.array([len(x) for x in ids])
    y_all = np.asarray(labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        p["model_name"], num_labels=2
    ).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"]
    )
    total = p["epochs"] * math.ceil(len(ids) / p["batch_size"])
    sched = get_linear_schedule_with_warmup(opt, int(p["warmup_ratio"] * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    step = 0
    for _ in range(p["epochs"]):
        for b in batches_by_length(lengths, p["batch_size"], rng):
            batch = tok.pad({"input_ids": [ids[i] for i in b]}, return_tensors="pt")
            batch = batch.to(device)
            y = torch.tensor(y_all[b], device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = torch.nn.functional.cross_entropy(model(**batch).logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0 or step == total:
                mlflow.log_metric("train_loss", loss.item(), step=step)
                print(f"  étape {step}/{total}  loss {loss.item():.4f}")

    model.save_pretrained(SAVE_DIR)
    tok.save_pretrained(SAVE_DIR)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "inconnu"


def dvc_lots_hash():
    try:
        with open("dvc.lock") as f:
            outs = yaml.safe_load(f)["stages"]["split"]["outs"]
    except (FileNotFoundError, KeyError):
        return "inconnu"
    return next(
        (o.get("md5", "inconnu") for o in outs if o["path"] == "data/lots"), "inconnu"
    )


def send_dispatch(run_id, lot):
    """Prévient GitHub qu'un modèle externe est prêt (contrat repository_dispatch)."""
    import requests

    r = requests.post(
        f"https://api.github.com/repos/{os.environ['GITHUB_REPO']}/dispatches",
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
        },
        json={
            "event_type": "external-model-trained",
            "client_payload": {"run_id": run_id, "lot": lot},
        },
        timeout=30,
    )
    r.raise_for_status()
    print("repository_dispatch envoyé : external-model-trained")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lot", type=int, required=True)
    ap.add_argument("--strategy", choices=["cumulative", "window"], default="window")
    ap.add_argument("--dispatch", action="store_true", help="prévenir GitHub à la fin")
    a = ap.parse_args(argv)

    with open("params.yaml") as f:
        p = yaml.safe_load(f)["transformer"]
    train, holdout = load_split(a.lot, a.strategy, p["window_size"])
    nom = f"distilcamembert-{a.strategy}-lot{a.lot:02d}"

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("sentiguard")
    with mlflow.start_run(run_name=nom) as run:
        mlflow.set_tags(
            {
                "nom": nom,
                "lot": str(a.lot),
                "strategie": a.strategy,
                "famille": "transformer",
                "modele": "distilcamembert",
                "git_commit": git_commit(),
                "dvc_lots_md5": dvc_lots_hash(),
            }
        )
        mlflow.log_params({"strategie": a.strategy, "lot": a.lot, **p})

        start = time.time()
        fine_tune(train["text"].tolist(), train["label"].tolist(), p)
        fit_seconds = time.time() - start

        cfg = {"max_length": p["max_length"], "predict_batch_size": 64}
        model = SentimentTransformer().load(SAVE_DIR, **cfg)
        pred, _ = model.predict_texts(holdout["text"].tolist())
        f1 = f1_score(holdout["label"], pred, average="macro")
        mlflow.log_metrics(
            {"n_train": len(train), "fit_seconds": fit_seconds, "quick_f1_holdout": f1}
        )

        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=SentimentTransformer(),
            artifacts={"model_dir": SAVE_DIR},
            model_config=cfg,
            code_paths=["src"],
            pip_requirements=model_requirements(),
        )
        mlflow.set_tag("model_uri", info.model_uri)

    print(f"{nom}  {len(train)} avis  F1 holdout = {f1:.3f}  ({fit_seconds / 60:.1f} min)")
    print(f"run_id = {run.info.run_id}")
    if a.dispatch:
        send_dispatch(run.info.run_id, a.lot)


if __name__ == "__main__":
    main()
