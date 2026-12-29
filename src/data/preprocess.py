import re
import unicodedata

PREPROCESS_VERSION = "v1"

_HTML = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_SPACES = re.compile(r"\s+")


def clean_text(text):
    """Nettoyage minimal : on garde accents, ponctuation et mots de négation."""
    text = unicodedata.normalize("NFC", str(text))
    text = _HTML.sub(" ", text)
    text = _URL.sub(" url ", text)
    return _SPACES.sub(" ", text).strip()


def clean_texts(texts):
    return [clean_text(t) for t in texts]
