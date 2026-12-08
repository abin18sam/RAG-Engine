"""Sentence-transformer embedding provider used by the RAG engine."""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np

from .models import EmbeddingError
from .model_loader import ModelLoader
from .tokenizer_engine import DEFAULT_MAX_TOKEN_LENGTH, TokenizerEngine
from .vector_processor import VectorProcessor

LOGGER = logging.getLogger(__name__)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"


class SentenceTransformerEmbedder:
    """Encode tokenizer-checked text as optionally normalized dense vectors."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: Optional[str] = None,
        batch_size: int = 32,
        max_seq_length: Optional[int] = None,
        overflow_strategy: str = "split",
        tokenizer_engine: Optional[TokenizerEngine] = None,
        normalize_embeddings: bool = True,
        expected_dimensions: Optional[int] = None,
        revision: Optional[str] = None,
        model_loader: Optional[ModelLoader] = None,
    ):
        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if max_seq_length is not None and (
            not isinstance(max_seq_length, int)
            or isinstance(max_seq_length, bool)
            or max_seq_length <= 0
        ):
            raise ValueError("max_seq_length must be greater than zero")
        if not isinstance(normalize_embeddings, bool):
            raise ValueError("normalize_embeddings must be a boolean")
        if expected_dimensions is not None and expected_dimensions <= 0:
            raise ValueError("expected_dimensions must be greater than zero")
        self.model_loader = model_loader or ModelLoader()
        loaded = self.model_loader.load(
            model_name=model_name,
            device=device,
            revision=revision,
            max_sequence_length=max_seq_length,
            expected_dimensions=expected_dimensions,
            associated_tokenizer=(
                getattr(tokenizer_engine, "tokenizer", None)
                if tokenizer_engine is not None
                else None
            ),
        )
        self.model = loaded.model
        self.loader_status = loaded.status
        self.model_configuration = loaded.configuration
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.expected_dimensions = expected_dimensions
        self.vector_processor = VectorProcessor(
            expected_dimensions=self.embedding_dimension,
            normalize_embeddings=False,
        )
        self.revision = revision
        self.max_seq_length = (
            loaded.status.max_sequence_length
            or getattr(self.model, "max_seq_length", DEFAULT_MAX_TOKEN_LENGTH)
        )
        self.tokenizer_engine = tokenizer_engine or TokenizerEngine(
            model_name=model_name,
            max_length=self.max_seq_length,
            overflow_strategy=overflow_strategy,
            revision=revision,
            tokenizer=loaded.tokenizer,
        )
        if self.tokenizer_engine.max_length > self.max_seq_length:
            raise ValueError(
                "tokenizer maximum length cannot exceed the embedding model limit"
            )
        self.preprocessor = TextPreprocessor()
        LOGGER.info("Loaded sentence-transformer model %s", model_name)

    @property
    def embedding_dimension(self) -> Optional[int]:
        get_dimension = getattr(
            self.model, "get_sentence_embedding_dimension", None
        )
        if get_dimension is not None:
            return get_dimension()
        return self.expected_dimensions

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Generate general-purpose vectors, preserving the legacy API."""
        return self._embed(texts, task="generic")

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Generate document vectors using the model's document encoder if available."""
        return self._embed(texts, task="document")

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Generate query vectors using the model's query encoder if available."""
        return self._embed(texts, task="query")

    def _embed(self, texts: Sequence[str], task: str) -> np.ndarray:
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

        tokenized = self.tokenizer_engine.tokenize(model_texts)
        for text_index, count, was_truncated in zip(
            range(len(tokenized.original_token_counts)),
            tokenized.original_token_counts,
            tokenized.truncated_inputs,
        ):
            if was_truncated:
                origin = origins[text_index]
                LOGGER.warning(
                    "Embedding input %d was explicitly truncated from %d tokens to the configured limit of %d",
                    origin,
                    count,
                    self.max_seq_length,
                )
        origins = [origins[index] for index in tokenized.origin_indices]
        model_texts = tokenized.texts

        try:
            encoder_name = {
                "document": "encode_document",
                "query": "encode_query",
            }.get(task)
            encoder = getattr(self.model, encoder_name, None) if encoder_name else None
            if not callable(encoder):
                encoder = self.model.encode
            vectors = encoder(
                model_texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings,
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
        if (
            self.expected_dimensions is not None
            and vectors.shape[1] != self.expected_dimensions
        ):
            raise EmbeddingError(
                "Embedding model returned {} dimensions; configuration requires {}".format(
                    vectors.shape[1], self.expected_dimensions
                )
            )

        combined: np.ndarray = np.zeros(
            (len(texts), vectors.shape[1]), dtype=np.float32
        )
        counts = np.zeros(len(texts), dtype=np.float32)
        for vector, origin in zip(vectors, origins):
            combined[origin] += vector
            counts[origin] += 1
        combined /= counts[:, None]
        if self.normalize_embeddings:
            norms = np.linalg.norm(combined, axis=1, keepdims=True)
            combined /= np.maximum(norms, 1e-12)
        return self.vector_processor.process(
            combined,
            expected_rows=len(texts),
        )

"""
text_preprocessor.py - cleans text BEFORE it goes to the embedding model.

Pipeline per text:
  type/encoding check -> cap huge input -> Unicode NFC -> drop invalid chars ->
  normalize newlines/whitespace -> empty/short check -> long-text handling ->
  duplicate detection (exact, optional near-duplicate)

Design rules:
  * Punctuation and casing are PRESERVED (modern embedding models were trained on
    natural text; lowercasing / stripping punctuation / stop-word removal hurts them).
  * Queries use .clean() (no dedup). Documents use .process() / .prepare() (with dedup).
"""

import hashlib
from html.parser import HTMLParser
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
_FENCED_CODE_RE = re.compile(r"(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$))")
_INLINE_CODE_RE = re.compile(r"(`+)[\s\S]*?\1")
_HTML_TAG_RE = re.compile(
    r"</?(?:html|head|body|title|p|div|span|br|h[1-6]|a|ul|ol|li|table|thead|tbody|tr|th|td|"
    r"script|style|noscript|"
    r"strong|em|b|i|code|pre|section|article|main|blockquote|figure|figcaption|meta|img)\b[^>]*>",
    flags=re.IGNORECASE,
)
_IGNORED_HTML_TAGS = {"script", "style", "noscript"}
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n")
_WORD_RE = re.compile(r"\w+")
_SHIFTS = np.arange(64, dtype=np.uint64)


class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.ignored_tag = None

    def handle_starttag(self, tag, _attrs):
        if tag.lower() in _IGNORED_HTML_TAGS:
            self.ignored_tag = tag.lower()

    def handle_endtag(self, tag):
        if tag.lower() == self.ignored_tag:
            self.ignored_tag = None

    def handle_data(self, data):
        if self.ignored_tag is None:
            self.parts.append(data)


def _strip_html_when_present(text: str) -> str:
    def strip_fragment(fragment: str) -> str:
        if not _HTML_TAG_RE.search(fragment):
            return fragment
        parser = _HTMLTextExtractor()
        parser.feed(fragment)
        parser.close()
        return " ".join(parser.parts)

    return _transform_outside_inline_code(text, strip_fragment)


def _transform_outside_inline_code(text: str, transform) -> str:
    parts = []
    start = 0
    for match in _INLINE_CODE_RE.finditer(text):
        before = transform(text[start:match.start()])
        if (
            match.start() > start
            and text[match.start() - 1].isspace()
            and before
            and not before[-1].isspace()
        ):
            before += " "
        parts.append(before)
        parts.append(match.group())
        if match.end() < len(text) and text[match.end()].isspace():
            parts.append(" ")
        start = match.end()
    parts.append(transform(text[start:]))
    return "".join(parts)


def _normalize_whitespace(text: str) -> str:
    parts = _FENCED_CODE_RE.split(text)
    normalized = []
    for index, part in enumerate(parts):
        if index % 2:
            normalized.append(part.strip("\r\n"))
        else:
            normalized.append(
                _transform_outside_inline_code(
                    part,
                    lambda fragment: " ".join(fragment.split()),
                )
            )
    return " ".join(piece for piece in normalized if piece).strip()


@dataclass
class PreprocessConfig:
    max_input_chars: int = 2_000_000   # hard safety cap applied BEFORE any regex work
    max_chars: int = 1500              # per-segment limit (~350-400 tokens; fits 384/512-token models)
    min_chars: int = 2                 # shorter cleaned texts are dropped
    long_text_mode: str = "split"      # "split" | "truncate" | "reject"
    normalize_quotes: bool = False     # preserve original quote characters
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
    status: str            # ok | empty | invalid_type | invalid_encoding | too_short | too_long | duplicate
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
            try:
                text = bytes(text).decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                return None, False, "invalid_encoding"
        elif not isinstance(text, str):
            return None, False, "invalid_type"
        if not text:
            return "", False, "empty"

        capped = len(text) > self.cfg.max_input_chars
        if capped:
            text = text[: self.cfg.max_input_chars]

        try:
            text.encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            return None, capped, "invalid_encoding"

        if not text.isascii():                       # NFC is the identity on ASCII: skip the cost
            text = unicodedata.normalize("NFC", text)
            text = text.replace("\ufffd", "")        # decoding-error markers
            if self.cfg.normalize_quotes:
                text = text.translate(_QUOTE_TABLE)
        text = text.replace("\r\n", "\n").translate(_NEWLINE_TABLE)
        text = _INVALID_RE.sub("", text)
        code_parts = _FENCED_CODE_RE.split(text)
        for index in range(0, len(code_parts), 2):
            code_parts[index] = _strip_html_when_present(code_parts[index])
        text = _normalize_whitespace("".join(code_parts))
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
