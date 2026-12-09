"""Interface commune à tous les modèles SentiGuard.

Tout modèle (factice, TF-IDF, DistilCamemBERT) expose :
    predict(textes) -> (labels, probabilités)
- labels : liste d'entiers, 0 = négatif, 1 = positif
- probabilités : liste de floats dans [0, 1], probabilité que l'avis soit POSITIF
"""

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol


class SentimentModel(Protocol):
    name: str

    def predict(self, texts: Sequence[str]) -> tuple[list[int], list[float]]: ...


POSITIVE = {
    "génial", "excellent", "magnifique", "superbe", "bon", "bien",
    "recommande", "chef", "drôle", "émouvant",
}
NEGATIVE = {
    "nul", "mauvais", "ennuyeux", "décevant", "horrible", "navet",
    "raté", "pire", "long", "lent",
}


class DummyModel:
    """Modèle factice à base de mots-clés, en attendant les vrais modèles."""

    name = "dummy-keywords"

    def predict(self, texts):
        labels, probas = [], []
        for text in texts:
            words = re.findall(r"\w+", text.lower())
            score = sum(w in POSITIVE for w in words) - sum(
                w in NEGATIVE for w in words
            )
            p = min(max(0.5 + 0.15 * score, 0.05), 0.95)
            labels.append(int(p >= 0.5))
            probas.append(p)
        return labels, probas


@lru_cache
def get_model() -> SentimentModel:
    """Modèle servi par l'API. Plus tard : charger le champion depuis MLflow."""
    return DummyModel()
