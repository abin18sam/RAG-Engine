"""Batch execution, progress reporting, retries, and partial recovery."""

from dataclasses import dataclass, field
import hashlib
import logging
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from uuid import uuid4

import numpy as np

from .embedding_generator import EmbeddingGenerator
from .config import IngestionConfig
from .input_manager import EmbeddingText
from .models import Chunk, EmbeddingError
from .retry import retry_call

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchProgress:
    total_items: int
    batch_size: int
    total_batches: int
    completed_batches: int
    failed_batches: int
    completed_items: int
    failed_items: int
    current_batch: int
    status: str


@dataclass(frozen=True)
class FailedBatch:
    batch_index: int
    start_index: int
    end_index: int
    item_ids: Tuple[str, ...]
    attempts: int
    error: str


@dataclass(frozen=True)
class BatchProcessingResult:
    input_type: str
    vectors: np.ndarray
    ids: List[str]
    document_ids: List[Optional[str]]
    metadata: List[Dict[str, Any]]
    input_ids: List[str]
    input_document_ids: List[Optional[str]]
    input_fingerprints: List[str]
    batch_size: int
    total_items: int
    total_batches: int
    completed_batch_indices: Tuple[int, ...]
    failures: List[FailedBatch] = field(default_factory=list)
    model_name: Optional[str] = None
    model_revision: Optional[str] = None

    @property
    def completed_batches(self) -> int:
        return len(self.completed_batch_indices)

    @property
    def failed_batches(self) -> int:
        return len(self.failures)

    @property
    def completed_items(self) -> int:
        return len(self.ids)

    @property
    def failed_item_ids(self) -> List[str]:
        return [
            item_id
            for failure in self.failures
            for item_id in failure.item_ids
        ]

    @property
    def status(self) -> str:
        if not self.failures:
            return "completed"
        if self.completed_batches:
            return "partial"
        return "failed"

    def raise_for_failures(self) -> None:
        if self.failures:
            raise BatchProcessingError(self)


class BatchProcessingError(EmbeddingError):
    """Explicit error carrying the successful partial batch result."""

    def __init__(self, result: BatchProcessingResult):
        self.result = result
        super().__init__(
            "Embedding batch processing {}: {} of {} batch(es) failed".format(
                result.status, result.failed_batches, result.total_batches
            )
        )


class BatchProcessor:
    """Process document chunks in bounded batches and report recoverable failures."""

    def __init__(
        self,
        generator: EmbeddingGenerator,
        batch_size: Optional[int] = None,
        max_attempts: Optional[int] = None,
        backoff_seconds: Optional[float] = None,
        config: Optional[IngestionConfig] = None,
    ):
        if not isinstance(generator, EmbeddingGenerator):
            raise TypeError("generator must be an EmbeddingGenerator")
        if config is not None and not isinstance(config, IngestionConfig):
            raise TypeError("config must be an IngestionConfig")
        batch_size = (
            batch_size
            if batch_size is not None
            else config.embedding_batch_size
            if config is not None
            else generator.batch_size
        )
        max_attempts = (
            max_attempts
            if max_attempts is not None
            else config.max_retries
            if config is not None
            else 3
        )
        backoff_seconds = (
            backoff_seconds
            if backoff_seconds is not None
            else config.backoff_seconds
            if config is not None
            else 0.5
        )
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be greater than zero")
        if (
            not isinstance(max_attempts, int)
            or isinstance(max_attempts, bool)
            or max_attempts <= 0
        ):
            raise ValueError("max_attempts must be greater than zero")
        if (
            not isinstance(backoff_seconds, (int, float))
            or isinstance(backoff_seconds, bool)
            or not math.isfinite(backoff_seconds)
            or backoff_seconds < 0
        ):
            raise ValueError("backoff_seconds must be finite and non-negative")
        self.generator = generator
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds

    def process_documents(
        self,
        chunks: Sequence[Union[Chunk, Mapping[str, Any], str]],
        on_progress: Optional[Callable[[BatchProgress], None]] = None,
    ) -> BatchProcessingResult:
        """Validate all chunks, then embed them in batches."""
        prepared = self.generator.input_manager.prepare_documents(chunks)
        items = prepared.items
        ids = [item.metadata["chunk_id"] for item in items]
        document_ids = [
            item.metadata.get("document_id") for item in items
        ]
        payloads = [self._as_chunk_payload(item) for item in items]

        def encode(start: int, end: int) -> np.ndarray:
            return self.generator.embed_documents(payloads[start:end]).vectors

        return self._run(
            "document",
            items,
            ids,
            document_ids,
            encode,
            on_progress=on_progress,
        )

    def process_texts(
        self,
        texts: Sequence[str],
        on_progress: Optional[Callable[[BatchProgress], None]] = None,
    ) -> BatchProcessingResult:
        """Embed unstructured text in batches, assigning stable IDs per result."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings")
        items = []
        ids = []
        fingerprints = []
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError("text at index {} must be a string".format(index))
            if not text.strip():
                raise ValueError(
                    "text at index {} cannot be empty or whitespace".format(index)
                )
            try:
                text.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    "text at index {} is not valid UTF-8".format(index)
                ) from exc
            items.append(EmbeddingText(text=text))
            ids.append(str(uuid4()))
            fingerprints.append(self._fingerprint(text))

        def encode(start: int, end: int) -> np.ndarray:
            return self.generator.embed_texts(
                [item.text for item in items[start:end]]
            )

        return self._run(
            "text",
            items,
            ids,
            [None] * len(items),
            encode,
            on_progress=on_progress,
            fingerprints=fingerprints,
        )

    def retry_failed(
        self,
        previous: BatchProcessingResult,
        inputs: Sequence[Union[Chunk, Mapping[str, Any], str]],
        on_progress: Optional[Callable[[BatchProgress], None]] = None,
    ) -> BatchProcessingResult:
        """Retry only failed batches after confirming the original input is unchanged."""
        if not isinstance(previous, BatchProcessingResult):
            raise TypeError("previous must be a BatchProcessingResult")
        if previous.input_type not in ("document", "text"):
            raise ValueError("only document and text batch results can be retried")
        if previous.batch_size != self.batch_size:
            raise ValueError("batch_size must match the original processing run")
        if not previous.failures:
            return previous
        if (
            previous.model_name
            != getattr(self.generator.embedder, "model_name", None)
            or previous.model_revision
            != getattr(self.generator.embedder, "revision", None)
        ):
            raise ValueError("the embedding model must match the original run")

        if previous.input_type == "document":
            prepared = self.generator.input_manager.prepare_documents(inputs)
            items = prepared.items
            ids = [item.metadata["chunk_id"] for item in items]
            document_ids = [
                item.metadata.get("document_id") for item in items
            ]
            fingerprints = [
                self._fingerprint(item.text) for item in items
            ]
            payloads = [self._as_chunk_payload(item) for item in items]

            def encode(start: int, end: int) -> np.ndarray:
                return self.generator.embed_documents(
                    payloads[start:end]
                ).vectors
        else:
            if isinstance(inputs, (str, bytes)):
                raise TypeError("texts must be a sequence of strings")
            items = []
            fingerprints = []
            for index, text in enumerate(inputs):
                if not isinstance(text, str):
                    raise TypeError("text at index {} must be a string".format(index))
                if not text.strip():
                    raise ValueError(
                        "text at index {} cannot be empty or whitespace".format(index)
                    )
                try:
                    text.encode("utf-8", errors="strict")
                except UnicodeEncodeError as exc:
                    raise ValueError(
                        "text at index {} is not valid UTF-8".format(index)
                    ) from exc
                items.append(EmbeddingText(text=text))
                fingerprints.append(self._fingerprint(text))
            ids = list(previous.input_ids)
            document_ids: List[Optional[str]] = [None] * len(items)

            def encode(start: int, end: int) -> np.ndarray:
                return self.generator.embed_texts(
                    [item.text for item in items[start:end]]
                )

        if len(items) != previous.total_items:
            raise ValueError("retry inputs must have the same number of items")
        if ids != previous.input_ids:
            raise ValueError("retry inputs do not match the original item IDs")
        if fingerprints != previous.input_fingerprints:
            raise ValueError("retry input content differs from the original batch")
        if document_ids != previous.input_document_ids:
            raise ValueError("retry document associations differ from the original batch")

        selected_batches = [failure.batch_index - 1 for failure in previous.failures]
        return self._run(
            previous.input_type,
            items,
            ids,
            document_ids,
            encode,
            on_progress=on_progress,
            fingerprints=fingerprints,
            selected_batches=selected_batches,
            previous=previous,
        )

    def _run(
        self,
        input_type: str,
        items: Sequence[EmbeddingText],
        ids: List[str],
        document_ids: List[Optional[str]],
        encode: Callable[[int, int], np.ndarray],
        on_progress: Optional[Callable[[BatchProgress], None]] = None,
        fingerprints: Optional[List[str]] = None,
        selected_batches: Optional[Sequence[int]] = None,
        previous: Optional[BatchProcessingResult] = None,
    ) -> BatchProcessingResult:
        total_items = len(items)
        total_batches = (
            (total_items + self.batch_size - 1) // self.batch_size
        )
        fingerprints = fingerprints or [
            self._fingerprint(item.text) for item in items
        ]

        vectors = None
        success_mask = [False] * total_items
        completed_batch_indices = set()
        failures: Dict[int, FailedBatch] = {}
        if previous is not None:
            failures = {
                failure.batch_index - 1: failure
                for failure in previous.failures
            }
            completed_batch_indices.update(previous.completed_batch_indices)
            if previous.vectors.shape[1] > 0:
                vectors = np.empty(
                    (total_items, previous.vectors.shape[1]),
                    dtype=np.float32,
                )
                index_by_id = {item_id: index for index, item_id in enumerate(ids)}
                for item_id, vector in zip(previous.ids, previous.vectors):
                    index = index_by_id[item_id]
                    vectors[index] = vector
                    success_mask[index] = True

        batch_indices = (
            list(selected_batches)
            if selected_batches is not None
            else list(range(total_batches))
        )
        for batch_position, batch_index in enumerate(batch_indices):
            start = batch_index * self.batch_size
            end = min(start + self.batch_size, total_items)
            prior_failure = failures.pop(batch_index, None)
            attempts = 0

            def run_batch():
                nonlocal attempts
                attempts += 1
                batch_vectors = encode(start, end)
                expected_dimensions = (
                    vectors.shape[1]
                    if vectors is not None
                    else self.generator.embedding_dimension
                )
                EmbeddingGenerator._validate_vectors(
                    batch_vectors,
                    end - start,
                    expected_dimensions,
                )
                if (
                    vectors is not None
                    and batch_vectors.shape[1] != vectors.shape[1]
                ):
                    raise EmbeddingError(
                        "Embedding dimensions changed between batches"
                    )
                return batch_vectors

            try:
                batch_vectors = retry_call(
                    run_batch,
                    max_retries=self.max_attempts,
                    backoff_seconds=self.backoff_seconds,
                    logger=LOGGER,
                    operation_name="embedding batch {}/{}".format(
                        batch_index + 1, total_batches
                    ),
                )
            except Exception as exc:
                failures[batch_index] = FailedBatch(
                    batch_index=batch_index + 1,
                    start_index=start,
                    end_index=end,
                    item_ids=tuple(ids[start:end]),
                    attempts=(prior_failure.attempts if prior_failure else 0)
                    + attempts,
                    error=str(exc),
                )
            else:
                if vectors is None:
                    vectors = np.empty(
                        (total_items, batch_vectors.shape[1]),
                        dtype=np.float32,
                    )
                vectors[start:end] = batch_vectors
                success_mask[start:end] = [True] * (end - start)
                completed_batch_indices.add(batch_index)

            current_status = self._status(
                completed_batch_indices,
                failures,
                is_final=batch_position == len(batch_indices) - 1,
            )
            if on_progress is not None:
                on_progress(
                    BatchProgress(
                        total_items=total_items,
                        batch_size=self.batch_size,
                        total_batches=total_batches,
                        completed_batches=len(completed_batch_indices),
                        failed_batches=len(failures),
                        completed_items=sum(success_mask),
                        failed_items=sum(
                            failure.end_index - failure.start_index
                            for failure in failures.values()
                        ),
                        current_batch=batch_index + 1,
                        status=current_status,
                    )
                )

        if not batch_indices and on_progress is not None:
            on_progress(
                BatchProgress(
                    total_items=total_items,
                    batch_size=self.batch_size,
                    total_batches=0,
                    completed_batches=0,
                    failed_batches=0,
                    completed_items=0,
                    failed_items=0,
                    current_batch=0,
                    status="completed",
                )
            )

        successful_indices = [
            index for index, success in enumerate(success_mask) if success
        ]
        if vectors is None:
            dimensions = self.generator.embedding_dimension or 0
            result_vectors = np.zeros((0, dimensions), dtype=np.float32)
        else:
            for target, source in enumerate(successful_indices):
                if target != source:
                    vectors[target] = vectors[source]
            result_vectors = vectors[:len(successful_indices)]

        return BatchProcessingResult(
            input_type=input_type,
            vectors=result_vectors,
            ids=[ids[index] for index in successful_indices],
            document_ids=[document_ids[index] for index in successful_indices],
            metadata=[dict(items[index].metadata) for index in successful_indices],
            input_ids=list(ids),
            input_document_ids=list(document_ids),
            input_fingerprints=list(fingerprints),
            batch_size=self.batch_size,
            total_items=total_items,
            total_batches=total_batches,
            completed_batch_indices=tuple(sorted(completed_batch_indices)),
            failures=[
                failures[index] for index in sorted(failures)
            ],
            model_name=getattr(self.generator.embedder, "model_name", None),
            model_revision=getattr(self.generator.embedder, "revision", None),
        )

    @staticmethod
    def _status(
        completed_batch_indices: set[int],
        failures: Mapping[int, FailedBatch],
        is_final: bool,
    ) -> str:
        if not is_final:
            return "running"
        if not failures:
            return "completed"
        if completed_batch_indices:
            return "partial"
        return "failed"

    @staticmethod
    def _as_chunk_payload(item: EmbeddingText) -> Dict[str, Any]:
        metadata = item.metadata
        return {
            "id": metadata["chunk_id"],
            "document_id": metadata["document_id"],
            "text": item.text,
            "metadata": dict(metadata),
            "position": metadata["position"],
            "previous_chunk_id": metadata.get("previous_chunk_id"),
            "next_chunk_id": metadata.get("next_chunk_id"),
            "section_title": metadata.get("section_title"),
        }

    @staticmethod
    def _fingerprint(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
