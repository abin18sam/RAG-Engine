"""LangChain recursive character splitting for plain text and JSON documents."""

import json
from typing import List, Optional, Sequence

from .cleaning import clean_text
from .config import DEFAULT_CHUNK_SEPARATORS
from .models import MissingDependencyError

DEFAULT_SEPARATORS = list(DEFAULT_CHUNK_SEPARATORS)


def _splitter(size: int, overlap: int, separators: Optional[Sequence[str]] = None):
    if size <= 0:
        raise ValueError("size must be greater than zero")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be between zero and size - 1")
    if separators is not None:
        if not separators or any(not isinstance(separator, str) for separator in separators):
            raise ValueError("separators must be a non-empty sequence of strings")
        if any(not separator for separator in separators[:-1]):
            raise ValueError("an empty separator is only allowed as the final fallback")
        separators = list(separators)
        if separators[-1]:
            separators.append("")

    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError as exc:
        raise MissingDependencyError(
            "Recursive character splitting requires langchain-text-splitters; "
            "install it with `python -m pip install -U langchain-text-splitters`"
        ) from exc

    options = {
        "chunk_size": size,
        "chunk_overlap": overlap,
        "length_function": len,
        "separators": list(separators) if separators is not None else DEFAULT_SEPARATORS,
        "keep_separator": True,
        "strip_whitespace": True,
        "is_separator_regex": False,
    }
    return RecursiveCharacterTextSplitter(**options)


def chunk_text(
    text: str,
    size: int = 800,
    overlap: int = 120,
    separators: Optional[Sequence[str]] = None,
) -> List[str]:
    """Split cleaned text recursively, preferring paragraphs, then lines and words."""
    splitter = _splitter(size, overlap, separators)
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return splitter.split_text(cleaned)


def chunk_json_document(
    document_json: str,
    size: int = 800,
    overlap: int = 120,
    separators: Optional[Sequence[str]] = None,
) -> List[str]:
    """Split only the `text` field of a JSON document representation."""
    if not isinstance(document_json, str):
        raise TypeError("document_json must be a JSON string")
    try:
        document = json.loads(document_json)
    except json.JSONDecodeError as exc:
        raise ValueError("document_json is not valid JSON") from exc
    if not isinstance(document, dict):
        raise ValueError("document_json must contain a JSON object")
    text = document.get("text")
    if not isinstance(text, str):
        raise ValueError("document_json must contain a string `text` field")
    return chunk_text(text, size=size, overlap=overlap, separators=separators)
