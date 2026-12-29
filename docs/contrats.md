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
   Le pipeline appelle `src.data.preprocess.clean_texts` :
   - c'est une fonction définie au niveau du module (pas de `lambda`), sinon le
     modèle ne peut pas être sérialisé ;
   - le modèle enregistré ne contient qu'une **référence** à cette fonction : on ne
     la modifie plus une fois des modèles enregistrés (créer `clean_texts_v2` si besoin) ;
   - tout environnement qui charge un modèle (API, image Docker, CI) contient `src/`.
3. `predict_proba` disponible (SVM via `CalibratedClassifierCV`).
4. Labels 0 = négatif, 1 = positif (comme dans les lots).
5. Chaque modèle est enregistré avec `mlflow.sklearn.log_model` **dans son run**
   (pas dans le Model Registry) par `train.py`.
6. Chaque run porte un nom lisible `<modèle>-<stratégie>-lot<NN>`, ex.
   `logreg-cumulative-lot03` ou `distilcamembert-window-lot01`, à la fois comme
   `run_name` et dans le tag `nom` (affiché par `/health`).

## Cycle de vie du modèle (MLflow Model Registry)

Nom du modèle enregistré : `sentiguard`.

| Étape | Qui | Action |
|---|---|---|
| Entraînement | `train.py` (Membre 1) | un run MLflow par candidat, modèle loggé dans le run |
| Sélection | `gate.py` (Membre 1) | évalue les candidats ; si le gate passe, enregistre **uniquement le gagnant** sous `sentiguard` avec l'alias `challenger` |
| Déploiement | `cd.yml` (Membre 2) | construit l'image à partir de `models:/sentiguard@challenger`, déploie, smoke test |
| Promotion | `cd.yml` (Membre 2) | smoke test OK : alias `champion` déplacé sur cette version |
| Rollback | `cd.yml` (Membre 2) | smoke test KO : `champion` reste sur la version précédente |

L'API sert toujours `models:/sentiguard@champion`.

Tests comportementaux des candidats : `gate.py` / `evaluate.py` appelle
`evaluate(model)` de `src/evaluation/behavioral.py` sur chaque candidat.
*À confirmer : import de la fonction, ou option `--model-uri` du script.*

## Chargement d'un modèle enregistré (MLflow 3)

Depuis MLflow 3, un modèle loggé est un objet à part (*LoggedModel*), lié au run
mais **pas rangé dans ses artefacts**. Chaque run porte son adresse dans le tag
`model_uri` (ex. `models:/m-91336737eb0a4e8ebdd5019fefcd436d`).

- ✅ Charger via le tag : `uri = MlflowClient().get_run(run_id).data.tags["model_uri"]`
- ❌ Ne pas utiliser `runs:/<run_id>/model` : avec DagsHub, le modèle n'est pas trouvé.

Selon la famille du modèle (tag `famille`) :

| Famille | Chargement | Prédiction conforme au contrat |
|---|---|---|
| `tfidf` | `mlflow.sklearn.load_model(uri)` | `proba = m.predict_proba(textes)[:, 1]`, `label = proba >= 0.5` |
| `transformer` | `mlflow.pyfunc.load_model(uri).unwrap_python_model()` | `labels, probas = m.predict_texts(textes)` |

Le modèle transformer embarque son code (`code_paths=["src"]`) et la liste de ses
dépendances (torch, transformers…), à installer dans l'environnement qui le charge.

## Environnement

- Python 3.12 partout (local, CI, Docker).
- Versions fixées dans `requirements.txt` : `scikit-learn` (obligatoire, un modèle
  sérialisé dépend de sa version), et proposé : `mlflow`, `numpy`.

## API (Membre 2)

| Route | Méthode | Entrée | Sortie |
|---|---|---|---|
| `/health` | GET | — | `{"status": "ok", "model": "<name>", "version": "<commit>"}` |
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
