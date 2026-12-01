"""Sentence-transformer embedding provider used by the RAG engine."""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np

from .models import EmbeddingError, MissingDependencyError

LOGGER = logging.getLogger(__name__)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"


class SentenceTransformerEmbedder:
    """Encode text as normalized dense vectors with all-mpnet-base-v2 by default."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: Optional[str] = None,
        batch_size: int = 32,
    ):
        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise MissingDependencyError(
                "SentenceTransformerEmbedder requires sentence-transformers; "
                "install it with `pip install -e \".[semantic]\"`"
            ) from exc

        try:
            self.model = SentenceTransformer(model_name, device=device)
        except Exception as exc:
            raise EmbeddingError(
                "Could not load embedding model {!r}: {}".format(model_name, exc)
            ) from exc
        self.model_name = model_name
        self.batch_size = batch_size
        self.preprocessor = TextPreprocessor()
        LOGGER.info("Loaded sentence-transformer model %s", model_name)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        model_texts, origins = [], []
        for origin, text in enumerate(texts):
            result = self.preprocessor.process(text, dedupe=False)
            if result.truncated:
                LOGGER.warning(
                    "Embedding input %d was capped at %d characters",
                    origin,
                    self.preprocessor.cfg.max_input_chars,
                )
            if not result.texts:
                raise EmbeddingError(
                    "Text preprocessing rejected input {} with status {!r}".format(
                        origin, result.status
                    )
                )
            model_texts.extend(result.texts)
            origins.extend([origin] * len(result.texts))

        try:
            vectors = self.model.encode(
                model_texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = np.asarray(vectors, dtype=np.float32)
        except Exception as exc:
            raise EmbeddingError("Could not encode text with {!r}: {}".format(self.model_name, exc)) from exc

        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(model_texts)
            or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()
        ):
            raise EmbeddingError(
                "Embedding model returned invalid vector shape {}".format(vectors.shape)
            )

        combined = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
        counts = np.zeros(len(texts), dtype=np.float32)
        for vector, origin in zip(vectors, origins):
            combined[origin] += vector
            counts[origin] += 1
        combined /= counts[:, None]
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        combined /= np.maximum(norms, 1e-12)
        return combined

"""
text_preprocessor.py - cleans text BEFORE it goes to the embedding model.

Pipeline per text:
  type check -> cap huge input -> Unicode NFKC -> drop invalid chars ->
  normalize newlines/whitespace -> empty/short check -> long-text handling ->
  duplicate detection (exact, optional near-duplicate)

Design rules:
  * Punctuation and casing are PRESERVED (modern embedding models were trained on
    natural text; lowercasing / stripping punctuation / stop-word removal hurts them).
  * Queries use .clean() (no dedup). Documents use .process() / .prepare() (with dedup).
"""

import hashlib
import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# --------------------------------------------------------------------------
# Precompiled patterns (compiled once; this is where most of the speed comes from)
# --------------------------------------------------------------------------

# Control chars (keeps \t and \n), C1 controls, zero-width/bidi marks, BOM,
# U+FFFD replacement char (a decoding-error marker), non-characters, lone surrogates.
_INVALID_RE = re.compile(
    "[\x00-\x08\x0e-\x1f\x7f-\x9f"
    "\u200b-\u200f\u202a-\u202e\u2060-\u2064\u206a-\u206f"
    "\ufeff\ufdd0-\ufdef\ufff0-\uffff"
    "\ud800-\udfff]"
)
_NEWLINE_TABLE = {ord(c): "\n" for c in "\r\x0b\x0c\x85\u2028\u2029"}
_QUOTE_TABLE = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
_HSPACE_RE = re.compile(r"[^\S\n]+")          # any whitespace except newline
_NL_SPACE_RE = re.compile(r" ?\n ?")
_MANY_NL_RE = re.compile(r"\n{3,}")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n")
_WORD_RE = re.compile(r"\w+")
_SHIFTS = np.arange(64, dtype=np.uint64)


@dataclass
class PreprocessConfig:
    max_input_chars: int = 2_000_000   # hard safety cap applied BEFORE any regex work
    max_chars: int = 1500              # per-segment limit (~350-400 tokens; fits 384/512-token models)
    min_chars: int = 2                 # shorter cleaned texts are dropped
    long_text_mode: str = "split"      # "split" | "truncate" | "reject"
    normalize_quotes: bool = True      # curly quotes -> straight quotes (dashes etc. are kept)
    lowercase: bool = False            # keep False for modern embedders
    dedupe: bool = True                # exact duplicate detection (case/whitespace-insensitive)
    near_dup: bool = False             # SimHash near-duplicate detection (slower)
    near_dup_hamming: int = 3          # max differing bits (0-3) out of 64 to count as near-duplicate
    near_dup_min_words: int = 12       # near-dup is unreliable on very short texts, so skip them

    def __post_init__(self):
        if self.long_text_mode not in ("split", "truncate", "reject"):
            raise ValueError("long_text_mode must be 'split', 'truncate' or 'reject'")
        if self.max_chars < 1 or self.max_input_chars < 1 or self.min_chars < 0:
            raise ValueError("max_chars/max_input_chars must be >= 1 and min_chars >= 0")
        if not 0 <= self.near_dup_hamming <= 3:
            raise ValueError("near_dup_hamming must be 0..3 (the 4-band index guarantees recall up to 3)")


@dataclass
class PreprocessResult:
    texts: list            # cleaned segments ready for the embedder (empty if dropped)
    status: str            # ok | empty | invalid_type | too_short | too_long | duplicate | near_duplicate
    truncated: bool = False
    split: bool = False


class TextPreprocessor:
    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.cfg = config or PreprocessConfig()
        self._seen: set[bytes] = set()
        self._bands: dict[tuple[int, int], list[int]] = {}
        self._lock = threading.Lock()
        self.stats: Counter = Counter()

    # ------------------------------------------------------------------ cleaning
    def _normalize(self, text) -> tuple[Optional[str], bool, str]:
        """Returns (cleaned_or_None, input_was_capped, error_status)."""
        if text is None:
            return "", False, "empty"
        if isinstance(text, (bytes, bytearray)):
            text = bytes(text).decode("utf-8", errors="replace")
        elif not isinstance(text, str):
            return None, False, "invalid_type"
        if not text:
            return "", False, "empty"

        capped = len(text) > self.cfg.max_input_chars
        if capped:
            text = text[: self.cfg.max_input_chars]

        if not text.isascii():                       # NFKC is the identity on ASCII: skip the cost
            text = unicodedata.normalize("NFKC", text)
            text = text.replace("\ufffd", "")        # decoding-error markers
            if self.cfg.normalize_quotes:
                text = text.translate(_QUOTE_TABLE)
        text = text.replace("\r\n", "\n").translate(_NEWLINE_TABLE)
        text = _INVALID_RE.sub("", text)
        text = _HSPACE_RE.sub(" ", text)
        text = _NL_SPACE_RE.sub("\n", text)
        text = _MANY_NL_RE.sub("\n\n", text).strip()
        if self.cfg.lowercase:
            text = text.lower()
        return text, capped, ""

    def clean(self, text) -> str:
        """Stateless cleaning (no dedup, no length handling). Use this for QUERIES."""
        cleaned, _, _ = self._normalize(text)
        return cleaned or ""

    # ------------------------------------------------------------------ long text
    def _truncate(self, text: str) -> str:
        m = self.cfg.max_chars
        cut = text.rfind(" ", 0, m)
        return text[: cut if cut >= m // 2 else m].strip()

    def _split(self, text: str) -> list[str]:
        m = self.cfg.max_chars
        parts, cur, cur_len = [], [], 0
        for s in _SENT_SPLIT_RE.split(text):
            s = s.strip()
            while len(s) > m:                         # oversized sentence/URL/blob: hard split
                cut = s.rfind(" ", 0, m)
                cut = cut if cut >= m // 2 else m
                if cur:
                    parts.append(" ".join(cur))
                    cur, cur_len = [], 0
                parts.append(s[:cut].strip())
                s = s[cut:].strip()
            if not s:
                continue
            add = len(s) + (1 if cur else 0)
            if cur and cur_len + add > m:
                parts.append(" ".join(cur))
                cur, cur_len, add = [], 0, len(s)
            cur.append(s)
            cur_len += add
        if cur:
            parts.append(" ".join(cur))
        return [p for p in parts if p]

    # ------------------------------------------------------------------ duplicates
    @staticmethod
    def _simhash(text: str, min_words: int) -> Optional[int]:
        toks = _WORD_RE.findall(text.lower())
        if len(toks) < min_words:
            return None
        hs = np.fromiter(
            (int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") for s in toks),
            dtype=np.uint64, count=len(toks),
        )
        ones = ((hs[:, None] >> _SHIFTS) & np.uint64(1)).sum(axis=0, dtype=np.int64)
        return sum(1 << int(i) for i in np.flatnonzero(ones * 2 > len(hs)))

    def _duplicate_kind(self, seg: str) -> Optional[str]:
        key = hashlib.blake2b(seg.casefold().encode(), digest_size=16).digest()
        sh = self._simhash(seg, self.cfg.near_dup_min_words) if self.cfg.near_dup else None
        with self._lock:
            if key in self._seen:
                return "duplicate"
            if sh is not None:
                bands = [(i, (sh >> (16 * i)) & 0xFFFF) for i in range(4)]  # pigeonhole: <=3 bit diff => 1 band equal
                for b in bands:
                    for other in self._bands.get(b, ()):
                        if bin(sh ^ other).count("1") <= self.cfg.near_dup_hamming:
                            return "near_duplicate"
                for b in bands:
                    self._bands.setdefault(b, []).append(sh)
            self._seen.add(key)
        return None

    def reset(self) -> None:
        """Forget all seen texts (start a fresh dedup session)."""
        with self._lock:
            self._seen.clear()
            self._bands.clear()

    # ------------------------------------------------------------------ main API
    def process(self, text, *, dedupe: Optional[bool] = None) -> PreprocessResult:
        self.stats["processed"] += 1
        cleaned, capped, err = self._normalize(text)
        if cleaned is None:
            self.stats[err] += 1
            return PreprocessResult([], err)
        if not cleaned:
            self.stats["empty"] += 1
            return PreprocessResult([], "empty")
        if len(cleaned) < self.cfg.min_chars:
            self.stats["too_short"] += 1
            return PreprocessResult([], "too_short")

        did_split, truncated = False, capped
        if len(cleaned) > self.cfg.max_chars:
            mode = self.cfg.long_text_mode
            if mode == "reject":
                self.stats["too_long"] += 1
                return PreprocessResult([], "too_long", truncated=capped)
            if mode == "truncate":
                cleaned, truncated, segs = self._truncate(cleaned), True, None
                segs = [cleaned]
            else:
                segs = self._split(cleaned)
                did_split = len(segs) > 1
        else:
            segs = [cleaned]

        do_dedupe = self.cfg.dedupe if dedupe is None else dedupe
        kept, drop_reason = [], None
        for seg in segs:
            if len(seg) < self.cfg.min_chars:
                continue
            kind = self._duplicate_kind(seg) if do_dedupe else None
            if kind:
                drop_reason = drop_reason or kind
            else:
                kept.append(seg)

        if not kept:
            status = drop_reason or "too_short"
            self.stats[status] += 1
            return PreprocessResult([], status, truncated, did_split)
        self.stats["ok"] += 1
        return PreprocessResult(kept, "ok", truncated, did_split)

    def prepare(self, texts: Sequence) -> tuple[list[str], list[int]]:
        """Batch helper for the embedder. Returns (clean_texts, origin_index) so every
        vector can be mapped back to the input it came from."""
        out, origin = [], []
        for i, t in enumerate(texts):
            out_texts = self.process(t).texts
            out += out_texts
            origin += [i] * len(out_texts)
        return out, origin
