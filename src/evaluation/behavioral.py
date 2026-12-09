"""Tests comportementaux : taux de réussite par catégorie.

Usage : python -m src.evaluation.behavioral --out reports/behavioral.json
"""

import argparse
import json
from pathlib import Path

from api.model import get_model

DATA_DIR = Path("tests/behavioral/data")


def load_cases(category, data_dir=DATA_DIR):
    with open(data_dir / f"{category}.json", encoding="utf-8") as f:
        return json.load(f)


def check_negation(model, cases):
    """Le label prédit doit être le label attendu."""
    labels, _ = model.predict([c["text"] for c in cases])
    return [label == c["label"] for label, c in zip(labels, cases)]


def check_invariance(model, cases):
    """Toutes les variantes neutres doivent avoir le même label."""
    results = []
    for c in cases:
        labels, _ = model.predict([c["template"].format(x) for x in c["fills"]])
        results.append(len(set(labels)) == 1)
    return results


def check_direction(model, cases):
    """La probabilité positive doit bouger dans le sens attendu."""
    results = []
    for c in cases:
        _, (p_base, p_mod) = model.predict([c["base"], c["modified"]])
        ok = p_mod >= p_base if c["direction"] == "up" else p_mod <= p_base
        results.append(ok)
    return results


def check_robustesse(model, cases):
    """Les variantes bruitées doivent garder le label de l'original."""
    results = []
    for c in cases:
        labels, _ = model.predict([c["original"], *c["variants"]])
        results.append(len(set(labels)) == 1)
    return results


CHECKS = {
    "negation": check_negation,
    "invariance": check_invariance,
    "direction": check_direction,
    "robustesse": check_robustesse,
}


def evaluate(model, data_dir=DATA_DIR):
    report = {"model": model.name, "pass_rate": {}, "n_cases": {}}
    for category, check in CHECKS.items():
        results = check(model, load_cases(category, data_dir))
        report["pass_rate"][category] = round(sum(results) / len(results), 4)
        report["n_cases"][category] = len(results)
    rates = report["pass_rate"].values()
    report["global"] = round(sum(rates) / len(CHECKS), 4)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/behavioral.json")
    a = ap.parse_args(argv)

    report = evaluate(get_model())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Modèle : {report['model']}")
    for category, rate in report["pass_rate"].items():
        print(f"  {category:12s} {rate:.0%}")
    print(f"  {'global':12s} {report['global']:.0%}  -> {out}")


if __name__ == "__main__":
    main()
