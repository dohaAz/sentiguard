from src.data.preprocess import PREPROCESS_VERSION, clean_text, clean_texts


def test_garde_accents_et_negation():
    # "pas" et "déçu" portent le sens : ils ne doivent jamais disparaître.
    assert clean_text("Je n'ai pas été déçu !") == "Je n'ai pas été déçu !"


def test_retire_le_html():
    assert clean_text("<br />Super film") == "Super film"


def test_remplace_les_liens():
    assert clean_text("voir http://exemple.fr ok") == "voir url ok"


def test_normalise_les_espaces():
    assert clean_text("  très   bon \n film ") == "très bon film"


def test_texte_vide():
    assert clean_text("") == ""


def test_clean_texts_garde_la_longueur():
    assert len(clean_texts(["a", "b", "c"])) == 3


def test_comportement_fige_et_version():
    # Test « figé » : si ce test échoue parce que clean_text a changé,
    # il faut AUSSI changer PREPROCESS_VERSION (et créer un nouveau lot de modèles).
    assert PREPROCESS_VERSION == "v1"
    assert clean_text("<b>Très   bon</b> https://x.fr") == "Très bon url"