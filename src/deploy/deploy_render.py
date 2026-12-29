"""Déploie une image GHCR sur Render, via le deploy hook du service.

Usage : python -m src.deploy.deploy_render --image ghcr.io/<owner>/sentiguard-api:<tag>
                                          [--service-url https://<service>.onrender.com]

- Le deploy hook (URL secrète, Settings du service Render) est lu dans la variable
  d'environnement RENDER_DEPLOY_HOOK ; il n'est jamais affiché.
- Avec --service-url, la version servie AVANT le déploiement est lue dans /health :
  l'image correspondante est écrite dans $GITHUB_OUTPUT (previous_image) pour le rollback.
"""

import argparse
import os

import httpx

NO_ROLLBACK = {"", "dev", "local"}


def hook_url(hook, image):
    """Ajoute l'image à déployer au deploy hook (paramètre imgURL)."""
    return str(httpx.URL(hook).copy_add_param("imgURL", image))


def online_version(service_url, timeout=120):
    """Version servie actuellement ("" si le service ne répond pas)."""
    try:
        r = httpx.get(f"{service_url.rstrip('/')}/health", timeout=timeout)
    except httpx.HTTPError:
        return ""
    return r.json().get("version", "") if r.status_code == 200 else ""


def previous_image(image, version):
    """Image à redéployer en cas de rollback ("" s'il n'y en a pas)."""
    if version in NO_ROLLBACK:
        return ""
    return f"{image.rsplit(':', 1)[0]}:{version}"


def trigger(hook, image):
    r = httpx.post(hook_url(hook, image), timeout=30)
    r.raise_for_status()
    return r.status_code


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--service-url")
    a = ap.parse_args(argv)

    previous = ""
    if a.service_url:
        previous = previous_image(a.image, online_version(a.service_url))
    status = trigger(os.environ["RENDER_DEPLOY_HOOK"], a.image)
    print(f"Déploiement demandé à Render (HTTP {status}) : {a.image}")
    print(f"Image précédente : {previous or '(aucune)'}")

    if out := os.getenv("GITHUB_OUTPUT"):
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"previous_image={previous}\n")


if __name__ == "__main__":
    main()
