"""Smoke test : vérifie qu'une API SentiGuard déployée répond correctement.

Usage : python -m src.deploy.smoke_test --url URL [--version SHA] [--timeout 900]
Code de sortie : 0 = OK, 1 = échec.
"""

import argparse
import sys
import time

import httpx


def wait_ready(client, version=None, timeout=900, interval=15):
    """Attend que /health réponde (et avec la bonne version si demandée).

    Le délai couvre le déploiement et le réveil d'un service gratuit endormi."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            r = client.get("/health")
            if r.status_code == 200:
                body = r.json()
                if version is None or body.get("version") == version:
                    return body
                info = f"version {body.get('version')} au lieu de {version}"
            else:
                info = f"HTTP {r.status_code}"
        except httpx.HTTPError as e:
            info = type(e).__name__
        if time.monotonic() >= deadline:
            raise TimeoutError(f"API pas prête après {timeout}s ({info})")
        print(f"  pas encore prête ({info}), nouvel essai dans {interval}s")
        time.sleep(interval)


def check_predictions(client):
    """Renvoie la liste des problèmes (liste vide = OK)."""
    errors = []

    r = client.post("/predict", json={"text": "Un film magnifique, je recommande !"})
    if r.status_code != 200:
        errors.append(f"/predict : HTTP {r.status_code}")
    else:
        body = r.json()
        if body.get("label") not in (0, 1) or not 0 <= body.get("proba", -1) <= 1:
            errors.append(f"/predict : réponse invalide {body}")

    r = client.post("/predict/batch", json={"texts": ["très bien", "très nul"]})
    if r.status_code != 200 or len(r.json().get("predictions", [])) != 2:
        errors.append(f"/predict/batch : HTTP {r.status_code}")

    r = client.post("/predict", json={"text": "   "})
    if r.status_code != 422:
        errors.append(f"texte vide : HTTP {r.status_code} au lieu de 422")

    return errors


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--version", help="commit attendu dans /health")
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args(argv)

    with httpx.Client(base_url=a.url, timeout=60) as client:
        try:
            health = wait_ready(client, a.version, a.timeout)
        except TimeoutError as e:
            print(f"ÉCHEC : {e}")
            return 1
        print(f"API prête : {health}")
        errors = check_predictions(client)

    if errors:
        print("ÉCHEC du smoke test :")
        for e in errors:
            print(" -", e)
        return 1
    print("OK : smoke test réussi")
    return 0


if __name__ == "__main__":
    sys.exit(main())
