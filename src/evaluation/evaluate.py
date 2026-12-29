import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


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
