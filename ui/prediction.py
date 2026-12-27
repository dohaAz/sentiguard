"""Page Streamlit : saisie d'un avis et affichage de la prédiction.

Lancer depuis la racine du projet (l'API doit tourner) :
    python -m streamlit run ui/prediction.py
"""

import httpx
import pandas as pd
import streamlit as st

from ui.api_client import API_URL, APIError, health, make_client, predict, predict_batch

st.set_page_config(page_title="SentiGuard — Prédiction", page_icon="🎬")

EXEMPLES = {
    "Positif": "Un film magnifique, des acteurs excellents. Je recommande !",
    "Négatif": "Un navet ennuyeux, le scénario est raté.",
    "Négation": "Ce film n'est pas bon du tout.",
}


@st.cache_resource
def get_client():
    return make_client()


def afficher(r):
    p = r["proba"]
    if r["label"] == 1:
        st.success(f"😊 Positif — confiance {p:.0%}")
    else:
        st.error(f"😞 Négatif — confiance {1 - p:.0%}")
    st.progress(p, text=f"Probabilité positive : {p:.0%}")


client = get_client()

st.title("🎬 SentiGuard — Analyse d'avis")
st.caption("Tapez un avis de film : l'API prédit s'il est positif ou négatif.")

with st.sidebar:
    st.subheader("État de l'API")
    st.code(API_URL)
    try:
        st.success(f"En ligne — modèle : {health(client)['model']}")
    except httpx.HTTPError:
        st.error("API injoignable. Lancez : uvicorn api.main:app")
        st.stop()

onglet_un, onglet_plusieurs = st.tabs(["Un avis", "Plusieurs avis"])

with onglet_un:
    for col, (nom, texte) in zip(st.columns(len(EXEMPLES)), EXEMPLES.items()):
        if col.button(f"Exemple : {nom}"):
            st.session_state.avis = texte
    texte = st.text_area("Votre avis", key="avis", height=150, max_chars=5000)
    if st.button("Analyser", type="primary", disabled=not texte.strip()):
        try:
            afficher(predict(client, texte))
        except APIError as e:
            st.warning(str(e))
        except httpx.HTTPError as e:
            st.error(f"Erreur de l'API : {e}")

with onglet_plusieurs:
    bloc = st.text_area("Un avis par ligne (100 maximum)", height=200)
    textes = [t.strip() for t in bloc.splitlines() if t.strip()]
    st.caption(f"{len(textes)} avis")
    if st.button(
        "Analyser tout", type="primary", disabled=not textes or len(textes) > 100
    ):
        try:
            preds = predict_batch(client, textes)
        except APIError as e:
            st.warning(str(e))
        except httpx.HTTPError as e:
            st.error(f"Erreur de l'API : {e}")
        else:
            df = pd.DataFrame(
                {
                    "avis": textes,
                    "sentiment": [p["sentiment"] for p in preds],
                    "proba positive": [p["proba"] for p in preds],
                }
            )
            n_pos = int((df["sentiment"] == "positif").sum())
            c1, c2 = st.columns(2)
            c1.metric("Positifs", n_pos)
            c2.metric("Négatifs", len(df) - n_pos)
            st.dataframe(
                df,
                hide_index=True,
                column_config={
                    "proba positive": st.column_config.ProgressColumn(
                        min_value=0, max_value=1, format="%.2f"
                    )
                },
            )
