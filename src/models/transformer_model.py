"""DistilCamemBERT empaqueté pour MLflow, conforme à l'interface commune :
predict_texts(textes) -> (labels, probabilités de la classe positive).

torch et transformers sont importés seulement au chargement du modèle,
pour que ce module reste importable sans eux (CI, tests).
"""

import mlflow.pyfunc
import pandas as pd


class SentimentTransformer(mlflow.pyfunc.PythonModel):
    name = "distilcamembert"

    def load_context(self, context):
        cfg = context.model_config or {}
        self.load(context.artifacts["model_dir"], **cfg)

    def load(self, model_dir, max_length=256, predict_batch_size=64, batch_size=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if batch_size is not None:  # nom utilisé par les premiers modèles enregistrés
            predict_batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device).eval()
        self.max_length, self.batch_size = max_length, predict_batch_size
        return self

    def predict_texts(self, texts):
        import torch

        texts, probas = list(texts), []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(
                texts[i : i + self.batch_size],
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**enc).logits
            probas += torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
        return [int(p >= 0.5) for p in probas], probas

    def predict(self, context, model_input, params=None):
        if isinstance(model_input, pd.DataFrame):
            model_input = model_input["text"]
        labels, probas = self.predict_texts(model_input)
        return pd.DataFrame({"label": labels, "proba": probas})
