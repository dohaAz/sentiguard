import mlflow.pyfunc
import mlflow.sklearn


class SklearnAdapter:
    """Enveloppe un pipeline scikit-learn pour respecter l'interface SentimentModel
    (api/model.py) : name + predict(textes) -> (labels, probabilités du positif)."""

    def __init__(self, pipeline, name):
        self.pipeline = pipeline
        self.name = name

    def predict(self, texts):
        proba = self.pipeline.predict_proba(list(texts))[:, 1]
        # Règle du contrat : label = (proba >= 0.5). .tolist() renvoie des listes
        # Python (et non des tableaux NumPy), comme l'attendent les tests comportementaux.
        labels = (proba >= 0.5).astype(int)
        return labels.tolist(), proba.tolist()


class TransformerAdapter:
    """Même rôle pour un modèle transformer (famille « transformer »).
    Non testé tant que le modèle de Doha n'est pas disponible."""

    def __init__(self, inner, name):
        self.inner = inner
        self.name = name

    def predict(self, texts):
        labels, probas = self.inner.predict_texts(list(texts))
        return list(labels), list(probas)


def load_adapter(uri, famille, nom):
    """Charge un modèle depuis une adresse MLflow et l'enveloppe."""
    if famille == "tfidf":
        return SklearnAdapter(mlflow.sklearn.load_model(uri), nom)
    if famille == "transformer":
        inner = mlflow.pyfunc.load_model(uri).unwrap_python_model()
        return TransformerAdapter(inner, nom)
    raise ValueError(f"Famille de modèle inconnue : {famille}")


def load_model(run):
    """Charge le modèle d'un run MLflow (adresse lue dans l'étiquette model_uri)."""
    tags = run.data.tags
    return load_adapter(tags["model_uri"], tags.get("famille", "tfidf"), tags["nom"])
