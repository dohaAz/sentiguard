import pytest
from fastapi.testclient import TestClient

from api.main import app
from ui.api_client import APIError, health, predict, predict_batch

client = TestClient(app)


def test_health():
    assert health(client)["status"] == "ok"


def test_predict():
    assert predict(client, "Film magnifique")["sentiment"] == "positif"


def test_predict_batch():
    preds = predict_batch(client, ["film nul", "excellent"])
    assert [p["label"] for p in preds] == [0, 1]


def test_texte_vide_message_clair():
    with pytest.raises(APIError, match="Texte invalide"):
        predict(client, "   ")
