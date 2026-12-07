import html
import re
import unicodedata
from collections.abc import Mapping


TOKENIZER_VERSION = "nfkc-casefold-html-alnum-v1"
_VIDEO = re.compile(r"\[\[\s*VIDEOID\s*:[^\]]*\]\]", re.IGNORECASE)
_TAGS = re.compile(r"<[^>]*>")
_TOKENS = re.compile(r"[^\W_]+", re.UNICODE)


def clean_for_encoder(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Text must be a string")
    text = _VIDEO.sub(" ", html.unescape(text))
    return unicodedata.normalize("NFKC", _TAGS.sub(" ", text))


def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("Text must be a string")
    text = html.unescape(text)
    text = _VIDEO.sub(" ", text)
    text = _TAGS.sub(" ", text)
    text = unicodedata.normalize("NFKC", text).casefold()
    return _TOKENS.findall(text)


def combine_metadata(item: dict) -> str:
    if not isinstance(item, Mapping):
        raise TypeError("Product metadata must be an object")
    fields = []
    for key in ("title", "store", "features", "description"):
        value = item.get(key, "")
        if value is None:
            continue
        if not isinstance(value, str):
            raise TypeError(f"Metadata field {key} must be a string or null")
        fields.append(value)
    return "\n".join(fields)


def combine_metadata_structured(item: dict) -> str:
    """Join non-empty catalog metadata fields with explicit labels so WordPiece/BPE/SentencePiece keep field boundaries."""
    if not isinstance(item, Mapping):
        raise TypeError("Product metadata must be an object")
    parts = []
    for label, key in (("Title", "title"), ("Store", "store"), ("Features", "features"), ("Description", "description")):
        value = item.get(key, "")
        if value is None:
            continue
        if not isinstance(value, str):
            raise TypeError(f"Metadata field {key} must be a string or null")
        stripped = value.strip()
        if stripped:
            parts.append(f"{label}: {stripped}")
    return " | ".join(parts)


def combine_reviews(instance: dict) -> str:
    if not isinstance(instance, Mapping):
        raise TypeError("Query instance must be an object")
    reviews = instance.get("reviews")
    if not isinstance(reviews, list) or len(reviews) != 5:
        raise ValueError("Each query must contain exactly five reviews")
    texts = []
    for review in reviews:
        if not isinstance(review, Mapping) or not isinstance(review.get("text"), str):
            raise TypeError("Each review must contain a string text field")
        texts.append(review["text"])
    return "\n".join(texts)
