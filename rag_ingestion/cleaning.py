"""Unicode-aware text normalization shared by loaders, chunking, and retrieval."""

import re
import unicodedata

_INVALID_RE = re.compile(
    "[\x00-\x08\x0e-\x1f\x7f-\x9f"
    "\u00ad\u034f\u061c\u180e\u200b\u200e\u200f"
    "\u202a-\u202e\u2060-\u2064\u2066-\u2069\u206a-\u206f"
    "\ufeff\ufdd0-\ufdef\ufff0-\uffff"
    "\ud800-\udfff]"
)
_NEWLINE_TABLE = {ord(char): "\n" for char in "\r\x0b\x0c\x85\u2028\u2029"}
_HORIZONTAL_WHITESPACE_RE = re.compile(r"[^\S\n]+")
_SPACE_AROUND_NEWLINE_RE = re.compile(r" *\n *")
_REPEATED_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize extracted text while preserving its natural wording and structure.

    Applies Unicode NFKC normalization, removes common invisible/control
    characters, normalizes line endings and horizontal whitespace, and retains
    at most one blank line between paragraphs. Case and punctuation are kept.
    """
    if not isinstance(text, str):
        raise TypeError("document text must be a string")
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").translate(_NEWLINE_TABLE)
    text = _INVALID_RE.sub("", text)
    text = _HORIZONTAL_WHITESPACE_RE.sub(" ", text)
    text = _SPACE_AROUND_NEWLINE_RE.sub("\n", text)
    text = _REPEATED_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def normalized_content(text: str) -> str:
    return " ".join(clean_text(text).casefold().split())
