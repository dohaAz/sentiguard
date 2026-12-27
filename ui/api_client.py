"""Client HTTP de l'API SentiGuard, utilisé par les pages Streamlit."""

import os

import httpx

API_URL = os.getenv("SENTIGUARD_API_URL", "http://localhost:8000")


class APIError(Exception):
    """Requête refusée par l'API (texte invalide)."""


def make_client(base_url=API_URL, timeout=10.0):
    return httpx.Client(base_url=base_url, timeout=timeout)


def _check(r):
    if r.status_code == 422:
        msgs = "; ".join(e["msg"] for e in r.json()["detail"])
        raise APIError(f"Texte invalide : {msgs}")
    r.raise_for_status()


def health(client):
    r = client.get("/health")
    r.raise_for_status()
    return r.json()


def predict(client, text):
    r = client.post("/predict", json={"text": text})
    _check(r)
    return r.json()


def predict_batch(client, texts):
    r = client.post("/predict/batch", json={"texts": texts})
    _check(r)
    return r.json()["predictions"]
