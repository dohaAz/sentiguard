import os
from typing import Annotated

from fastapi import Depends, FastAPI

from api.model import SentimentModel, get_model
from api.schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    Prediction,
    PredictRequest,
)

app = FastAPI(
    title="SentiGuard API",
    version="0.1.0",
    description="Analyse de sentiment d'avis de films (Allociné).",
)

Model = Annotated[SentimentModel, Depends(get_model)]


def to_predictions(model: SentimentModel, texts: list[str]) -> list[Prediction]:
    labels, probas = model.predict(texts)
    return [
        Prediction(
            label=label,
            sentiment="positif" if label == 1 else "negatif",
            proba=round(float(p), 4),
        )
        for label, p in zip(labels, probas)
    ]


@app.get("/health", response_model=HealthResponse)
def health(model: Model):
    return HealthResponse(
        status="ok", model=model.name, version=os.getenv("APP_VERSION", "dev")
    )


@app.post("/predict", response_model=Prediction)
def predict(req: PredictRequest, model: Model):
    return to_predictions(model, [req.text])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest, model: Model):
    return BatchResponse(predictions=to_predictions(model, req.texts))
