# Contrats d'interface

## Interface des modèles (définie par Membre 2)

Tout modèle servi par l'API ou évalué expose :

    predict(textes: list[str]) -> (labels: list[int], probabilités: list[float])

- `labels` : 0 = négatif, 1 = positif
- `probabilités` : probabilité que l'avis soit **positif**, dans [0, 1]
  (pour sklearn : `predict_proba(X)[:, 1]`)
- même longueur et même ordre que `textes`
- attribut `name` : nom lisible du modèle (affiché par `/health`)

L'interface est définie dans `api/model.py` (`SentimentModel`). L'adaptation d'un
modèle sklearn ou transformer vers cette interface est faite côté API.

## Règles pour les modèles TF-IDF (Membre 1 respecte)

1. Un seul `Pipeline` sklearn (TF-IDF + classifieur) qui prend du **texte brut** en entrée.
2. Tout prétraitement du texte est **à l'intérieur** du pipeline (pas de nettoyage externe).
3. `predict_proba` disponible (SVM via `CalibratedClassifierCV`).
4. Labels 0 = négatif, 1 = positif (comme dans les lots).
5. Enregistré avec `mlflow.sklearn.log_model` sous le nom de modèle `sentiguard`
   (à confirmer ensemble) ; l'API charge l'alias `champion`.

## API (Membre 2)

| Route | Méthode | Entrée | Sortie |
|---|---|---|---|
| `/health` | GET | — | `{"status": "ok", "model": "<name>"}` |
| `/predict` | POST | `{"text": "..."}` | `{"label": 0/1, "sentiment": "negatif"/"positif", "proba": float}` |
| `/predict/batch` | POST | `{"texts": ["...", ...]}` (1 à 100) | `{"predictions": [<prediction>, ...]}` |

Texte : 1 à 5000 caractères après suppression des espaces aux extrémités, sinon erreur 422.

## Résultat comportemental (Membre 2 → gate.py de Membre 1)

Commande : `python -m src.evaluation.behavioral --out reports/behavioral.json`

```json
{
  "model": "<name>",
  "pass_rate": {"negation": 0.0-1.0, "invariance": ..., "direction": ..., "robustesse": ...},
  "n_cases": {"negation": 10, ...},
  "global": 0.0-1.0
}
```

Le score prequential (tâche 2.1, S4) sera ajouté dans un fichier séparé
`reports/prequential.json`.
