"""Model-compatible tokenization and sequence-length management."""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

from .models import EmbeddingError, MissingDependencyError

DEFAULT_MAX_TOKEN_LENGTH = 384


@dataclass
class TokenizedBatch:
    texts: List[str]
    input_ids: List[List[int]]
    attention_mask: List[List[int]]
    token_type_ids: Optional[List[List[int]]]
    origin_indices: List[int]
    token_counts: List[int]
    original_token_counts: List[int]
    truncated_inputs: List[bool]


class TokenizerEngine:
    """Tokenize text, enforce model limits, and optionally pad batches."""

    def __init__(
        self,
        model_name: str,
        max_length: int = DEFAULT_MAX_TOKEN_LENGTH,
        overflow_strategy: str = "split",
        padding: Union[bool, str] = True,
        tokenizer=None,
        revision: Optional[str] = None,
    ):
        if not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero")
        if overflow_strategy not in ("split", "truncate", "reject"):
            raise ValueError("overflow_strategy must be 'split', 'truncate', or 'reject'")
        if padding not in (True, False, "max_length"):
            raise ValueError("padding must be True, False, or 'max_length'")
        if tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise MissingDependencyError(
                    "TokenizerEngine requires transformers; install it with "
                    "`python -m pip install -e \".[semantic]\"`"
                ) from exc
            try:
                tokenizer_options = {"use_fast": True}
                if revision is not None:
                    tokenizer_options["revision"] = revision
                tokenizer = AutoTokenizer.from_pretrained(
                    model_name, **tokenizer_options
                )
            except Exception as exc:
                raise EmbeddingError(
                    "Could not load tokenizer for {!r}: {}".format(model_name, exc)
                ) from exc

        self.model_name = model_name
        self.max_length = max_length
        self.overflow_strategy = overflow_strategy
        self.padding = padding
        self.tokenizer = tokenizer
        self.revision = revision
        self._special_token_count = tokenizer.num_special_tokens_to_add(pair=False)
        if self._special_token_count >= self.max_length:
            raise ValueError(
                "max_length must leave room for at least one content token"
            )

    def count_tokens(self, text: str) -> int:
        """Return the model tokenizer's count, including special tokens."""
        self._validate_text(text)
        encoded = self.tokenizer(
            text,
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )
        return len(self._single_row(encoded["input_ids"]))

    def tokenize(self, texts: Sequence[str]) -> TokenizedBatch:
        """Tokenize a batch and map split or truncated rows to their original inputs."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not one string")
        if not texts:
            return TokenizedBatch([], [], [], None, [], [], [], [])

        expanded_texts = []
        origin_indices = []
        original_token_counts = []
        truncated_inputs = []
        for origin, text in enumerate(texts):
            self._validate_text(text)
            token_count = self.count_tokens(text)
            original_token_counts.append(token_count)
            truncated = False
            if token_count <= self.max_length:
                segments = [text]
            elif self.overflow_strategy == "reject":
                raise EmbeddingError(
                    "Input {} has {} tokens; model limit is {}".format(
                        origin, token_count, self.max_length
                    )
                )
            elif self.overflow_strategy == "truncate":
                segments = [self._truncate_text(text)]
                truncated = True
            else:
                segments = self._split_text(text)

            for segment in segments:
                expanded_texts.append(segment)
                origin_indices.append(origin)
            truncated_inputs.append(truncated)

        encoded = self._batch_encode(expanded_texts)
        input_ids = self._rows(encoded["input_ids"], len(expanded_texts))
        token_counts = [len(row) for row in input_ids]
        if any(count > self.max_length for count in token_counts):
            raise EmbeddingError(
                "Tokenizer produced a sequence longer than the configured model limit"
            )

        attention_mask = self._rows(
            encoded.get("attention_mask"), len(expanded_texts)
        )
        token_type_values = encoded.get("token_type_ids")
        token_type_ids = (
            self._rows(token_type_values, len(expanded_texts))
            if token_type_values is not None
            else None
        )
        input_ids, attention_mask, token_type_ids = self._pad(
            input_ids, attention_mask, token_type_ids
        )

        return TokenizedBatch(
            texts=expanded_texts,
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            origin_indices=origin_indices,
            token_counts=token_counts,
            original_token_counts=original_token_counts,
            truncated_inputs=truncated_inputs,
        )

    def _split_text(self, text: str) -> List[str]:
        content = self.tokenizer(
            text,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        offsets = content.get("offset_mapping")
        if offsets and isinstance(offsets[0], (list, tuple)) and offsets[0] and isinstance(offsets[0][0], (list, tuple)):
            offsets = offsets[0]
        if not offsets:
            raise EmbeddingError(
                "Tokenizer for {!r} did not return token offsets for safe splitting".format(
                    self.model_name
                )
            )

        content_limit = self.max_length - self._special_token_count
        segments = []
        token_start = 0
        char_start = 0
        token_count = len(offsets)
        while token_start < token_count:
            token_end = min(token_start + content_limit, token_count)
            segment = ""
            segment_end = char_start
            while token_end > token_start:
                if token_end == token_count:
                    segment_end = len(text)
                else:
                    segment_end = offsets[token_end][0]
                segment = text[char_start:segment_end]
                if segment and self.count_tokens(segment) <= self.max_length:
                    break
                token_end -= 1
            if token_end <= token_start or not segment:
                raise EmbeddingError(
                    "Could not split an over-limit input at safe tokenizer boundaries"
                )
            segments.append(segment)
            token_start = token_end
            char_start = segment_end
        return segments

    def _truncate_text(self, text: str) -> str:
        content = self.tokenizer(
            text,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        offsets = content.get("offset_mapping")
        if offsets and isinstance(offsets[0], (list, tuple)) and offsets[0] and isinstance(offsets[0][0], (list, tuple)):
            offsets = offsets[0]
        content_limit = self.max_length - self._special_token_count
        if not offsets or len(offsets) < content_limit:
            raise EmbeddingError(
                "Tokenizer did not provide offsets needed to truncate safely"
            )

        end = offsets[content_limit - 1][1]
        truncated = text[:end]
        while truncated and self.count_tokens(truncated) > self.max_length:
            content_limit -= 1
            if content_limit <= 0:
                raise EmbeddingError("Could not truncate input within the model token limit")
            end = offsets[content_limit - 1][1]
            truncated = text[:end]
        if not truncated:
            raise EmbeddingError("Truncation removed all input text")
        return truncated

    def _batch_encode(self, texts: Sequence[str]):
        return self.tokenizer(
            list(texts),
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_attention_mask=True,
            return_token_type_ids=True,
        )

    def _pad(self, input_ids, attention_mask, token_type_ids):
        if self.padding is False:
            return input_ids, attention_mask, token_type_ids
        target_length = (
            self.max_length
            if self.padding == "max_length"
            else max(len(row) for row in input_ids)
        )
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None and any(len(row) < target_length for row in input_ids):
            raise EmbeddingError("Tokenizer has no pad token for requested batch padding")
        pad_id = 0 if pad_id is None else int(pad_id)
        padding_side = getattr(self.tokenizer, "padding_side", "right")

        padded_ids = []
        padded_masks = []
        padded_types = [] if token_type_ids is not None else None
        for row_index, (ids, mask) in enumerate(zip(input_ids, attention_mask)):
            count = target_length - len(ids)
            id_padding = [pad_id] * count
            mask_padding = [0] * count
            type_padding = [0] * count
            if padding_side == "left":
                padded_ids.append(id_padding + ids)
                padded_masks.append(mask_padding + mask)
                if padded_types is not None and token_type_ids is not None:
                    type_row = token_type_ids[row_index]
                    padded_types.append(type_padding + type_row)
            else:
                padded_ids.append(ids + id_padding)
                padded_masks.append(mask + mask_padding)
                if padded_types is not None and token_type_ids is not None:
                    type_row = token_type_ids[row_index]
                    padded_types.append(type_row + type_padding)
        return padded_ids, padded_masks, padded_types

    @staticmethod
    def _single_row(values):
        if values and isinstance(values[0], (list, tuple)):
            return values[0]
        return values

    @staticmethod
    def _rows(values, row_count: int):
        if values is None:
            raise EmbeddingError("Tokenizer did not return required token data")
        if row_count == 1 and values and isinstance(values[0], int):
            return [list(values)]
        rows = [list(row) for row in values]
        if len(rows) != row_count:
            raise EmbeddingError(
                "Tokenizer returned {} rows for {} input texts".format(
                    len(rows), row_count
                )
            )
        return rows

    @staticmethod
    def _validate_text(text: str) -> None:
        if not isinstance(text, str):
            raise TypeError("tokenizer input must be a string")
        try:
            text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError("tokenizer input is not valid UTF-8 text") from exc
        if not text.strip():
            raise ValueError("tokenizer input cannot be empty or whitespace")
