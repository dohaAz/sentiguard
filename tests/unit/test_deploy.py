import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.model import get_model
from src.deploy.deploy_render import hook_url, previous_image
from src.deploy.smoke_test import check_predictions, wait_ready

client = TestClient(app)
IMAGE = "ghcr.io/dohaaz/sentiguard-api"


def test_smoke_ok_sur_api_saine():
    assert check_predictions(client) == []


class BrokenModel:
    name = "cassé"

    def predict(self, texts):
        raise RuntimeError("modèle introuvable")


def test_smoke_detecte_api_cassee():
    app.dependency_overrides[get_model] = BrokenModel
    try:
        assert check_predictions(TestClient(app, raise_server_exceptions=False))
    finally:
        app.dependency_overrides.clear()


def test_wait_ready_bonne_version(monkeypatch):
    monkeypatch.setenv("APP_VERSION", "abc123")
    assert wait_ready(client, version="abc123", timeout=0)["version"] == "abc123"


def test_wait_ready_mauvaise_version(monkeypatch):
    monkeypatch.setenv("APP_VERSION", "ancienne")
    with pytest.raises(TimeoutError):
        wait_ready(client, version="nouvelle", timeout=0, interval=0)


def test_hook_url_ajoute_l_image_et_garde_la_cle():
    url = hook_url("https://api.render.com/deploy/srv-abc?key=secret", f"{IMAGE}:abc")
    assert url.startswith("https://api.render.com/deploy/srv-abc?key=secret&imgURL=")
    assert "ghcr.io%2Fdohaaz%2Fsentiguard-api%3Aabc" in url


def test_image_precedente():
    assert previous_image(f"{IMAGE}:nouveau", "ancien123") == f"{IMAGE}:ancien123"
    assert previous_image(f"{IMAGE}:nouveau", "") == ""
    assert previous_image(f"{IMAGE}:nouveau", "dev") == ""
