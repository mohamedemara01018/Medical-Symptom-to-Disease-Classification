"""Text cleaning helpers for NLP preprocessing."""

from __future__ import annotations

import re
from functools import lru_cache

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
except ImportError:
    nltk = None
    stopwords = None
    WordNetLemmatizer = None
    word_tokenize = None


_WHITESPACE_RE = re.compile(r"\s+")
_NON_TEXT_RE = re.compile(r"[^a-zA-Z\s]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>")


def basic_clean_text(text: str) -> str:
    """Lowercase and remove URLs, HTML, punctuation, digits, and extra spaces."""
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _NON_TEXT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _download_nltk_resource(resource: str, package: str) -> None:
    if nltk is None:
        return
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(package, quiet=True)


@lru_cache(maxsize=1)
def _nltk_tools():
    if nltk is None:
        return None, set()
    _download_nltk_resource("tokenizers/punkt", "punkt")
    _download_nltk_resource("corpora/stopwords", "stopwords")
    _download_nltk_resource("corpora/wordnet", "wordnet")
    _download_nltk_resource("corpora/omw-1.4", "omw-1.4")
    return WordNetLemmatizer(), set(stopwords.words("english"))


def tokenize_and_lemmatize(text: str) -> list[str]:
    """Tokenize, remove stopwords, and lemmatize text with NLTK."""
    cleaned = basic_clean_text(text)
    lemmatizer, stop_words = _nltk_tools()
    if lemmatizer is None or word_tokenize is None:
        return cleaned.split()

    tokens = word_tokenize(cleaned)
    return [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token.isalpha() and token not in stop_words and len(token) > 1
    ]


def clean_text(text: str) -> str:
    """Return normalized, tokenized, stop-word-free, lemmatized text."""
    return " ".join(tokenize_and_lemmatize(text))
