"""NLP preprocessing pipeline using spaCy and NLTK for cleaning, tokenization, and lemmatization."""

from __future__ import annotations

import html
import re
from functools import lru_cache

import nltk
import spacy
from nltk.corpus import stopwords

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z0-9'\s!?.,-]")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Keep negation and intensity cues so sentiment polarity is preserved.
_KEEP_NEGATIONS = {
    "no", "not", "nor", "never", "neither", "none", "nothing", "nowhere",
    "hardly", "barely", "scarcely", "without", "don't", "doesn't", "didn't",
    "won't", "wouldn't", "can't", "couldn't", "shouldn't", "isn't", "aren't",
    "wasn't", "weren't", "hasn't", "haven't", "very", "too", "but", "however",
}


def ensure_nltk_resources() -> None:
    """Download lightweight NLTK stopwords/punkt corpora if missing."""
    for pkg, path in (("stopwords", "corpora/stopwords"), ("punkt", "tokenizers/punkt")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


@lru_cache(maxsize=1)
def _get_spacy_nlp():
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return nlp


@lru_cache(maxsize=1)
def _get_stopwords() -> set[str]:
    ensure_nltk_resources()
    words = set(stopwords.words("english"))
    return words - _KEEP_NEGATIONS


def clean_noise(text: str) -> str:
    """Strip HTML entities/tags, URLs, and extraneous boilerplate whitespace."""
    unescaped = html.unescape(text)
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    no_urls = _URL_RE.sub(" ", no_tags)
    normalized = _NON_ALPHA_RE.sub(" ", no_urls.lower())
    return _MULTI_SPACE_RE.sub(" ", normalized).strip()


def preprocess_text(text: str) -> str:
    """Clean, tokenize, lemmatize, and remove low-signal stopwords for a single text."""
    return preprocess_batch([text])[0]


def preprocess_batch(texts: list[str], batch_size: int = 256) -> list[str]:
    """Batch-preprocess texts efficiently via spaCy nlp.pipe + NLTK stopword filtering."""
    cleaned_inputs = [clean_noise(t) for t in texts]
    nlp = _get_spacy_nlp()
    stop_set = _get_stopwords()

    outputs: list[str] = []
    for doc in nlp.pipe(cleaned_inputs, batch_size=batch_size):
        lemmas: list[str] = []
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            lemma = token.lemma_.strip().lower()
            if not lemma or lemma == "-pron-":
                lemma = token.text.lower()
            if lemma in stop_set and token.text.lower() not in _KEEP_NEGATIONS:
                continue
            if len(lemma) == 1 and not lemma.isalnum():
                continue
            lemmas.append(lemma)
        outputs.append(" ".join(lemmas) if lemmas else "empty")
    return outputs
