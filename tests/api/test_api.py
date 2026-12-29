from fastapi.testclient import TestClient

from api.main import app
from api.model import get_model

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["version"] == "dev"


def test_predict_positif():
    r = client.post("/predict", json={"text": "Film magnifique, je recommande"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == 1 and body["sentiment"] == "positif"
    assert 0.5 <= body["proba"] <= 1


def test_predict_negatif():
    r = client.post("/predict", json={"text": "Un navet nul et ennuyeux"})
    body = r.json()
    assert body["label"] == 0 and body["sentiment"] == "negatif"
    assert body["proba"] < 0.5


def test_texte_vide_refuse():
    assert client.post("/predict", json={"text": "   "}).status_code == 422


def test_champ_manquant_refuse():
    assert client.post("/predict", json={}).status_code == 422


def test_batch_garde_ordre_et_taille():
    texts = ["film génial", "film nul", "excellent"]
    r = client.post("/predict/batch", json={"texts": texts})
    assert r.status_code == 200
    labels = [p["label"] for p in r.json()["predictions"]]
    assert labels == [1, 0, 1]


def test_batch_vide_refuse():
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422


class FakeModel:
    name = "fake"

    def predict(self, texts):
        return [0] * len(texts), [0.1] * len(texts)


def test_api_utilise_le_modele_injecte():
    app.dependency_overrides[get_model] = FakeModel
    try:
        r = client.post("/predict", json={"text": "peu importe"})
        assert r.json() == {"label": 0, "sentiment": "negatif", "proba": 0.1}
        assert client.get("/health").json()["model"] == "fake"
    finally:
        app.dependency_overrides.clear()
