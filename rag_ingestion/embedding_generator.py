"""Generate embeddings for validated document chunks and user queries."""

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union
from uuid import uuid4

import numpy as np

from .input_manager import EmbeddingText, InputManager
from .interfaces import Embedder
from .models import Chunk, EmbeddingError


@dataclass(frozen=True)
class GeneratedEmbeddingBatch:
    input_type: str
    vectors: np.ndarray
    ids: List[str]
    document_ids: List[Optional[str]]
    metadata: List[Dict[str, Any]]
    model_name: Optional[str] = None
    model_revision: Optional[str] = None


class EmbeddingGenerator:
    """Create model vectors while retaining each input's identity and metadata."""

    def __init__(
        self,
        embedder: Embedder,
        input_manager: Optional[InputManager] = None,
        batch_size: Optional[int] = None,
    ):
        self.embedder = embedder
        self.input_manager = input_manager or InputManager()
        configured_batch_size = (
            getattr(embedder, "batch_size", 64)
            if batch_size is None
            else batch_size
        )
        if (
            not isinstance(configured_batch_size, int)
            or isinstance(configured_batch_size, bool)
            or configured_batch_size <= 0
        ):
            raise ValueError("batch_size must be greater than zero")
        self.batch_size = configured_batch_size

    def embed_text(self, text: str) -> np.ndarray:
        """Return one vector for one text."""
        vectors = self.embed_texts([text])
        return vectors[0]

    @property
    def embedding_dimension(self) -> Optional[int]:
        """Return the embedder's declared vector width when it is available."""
        return self._expected_dimensions()

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed arbitrary text inputs in bounded batches."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("texts must be a sequence of strings, not one string")
        if not texts:
            return np.zeros(
                (0, self._expected_dimensions() or 0), dtype=np.float32
            )
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("texts must contain only strings")
        for text in texts:
            if not text.strip():
                raise ValueError("text cannot be empty or whitespace")
            try:
                text.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise ValueError("text is not valid UTF-8") from exc

        batches = []
        expected_dimensions = self._expected_dimensions()
        for offset in range(0, len(texts), self.batch_size):
            batch = list(texts[offset:offset + self.batch_size])
            vectors = self._encode(batch, task="generic")
            self._validate_vectors(vectors, len(batch), expected_dimensions)
            if batches and vectors.shape[1] != batches[0].shape[1]:
                raise EmbeddingError(
                    "Embedding dimensions changed between generator batches"
                )
            batches.append(vectors)
        return np.vstack(batches)

    def embed_documents(
        self,
        chunks: Sequence[Union[Chunk, Mapping[str, Any], str]],
    ) -> GeneratedEmbeddingBatch:
        """Embed validated chunks and preserve chunk/document associations."""
        prepared = self.input_manager.prepare_documents(chunks)
        item_ids = [item.metadata["chunk_id"] for item in prepared.items]
        document_ids = [
            item.metadata.get("document_id") for item in prepared.items
        ]
        return self._generate(prepared.items, "document", item_ids, document_ids)

    def embed_query(
        self,
        query: str,
        query_id: Optional[str] = None,
    ) -> GeneratedEmbeddingBatch:
        """Embed one validated query and retain its caller or generated ID."""
        if query_id is None:
            query_id = str(uuid4())
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError("query_id cannot be empty")
        query_id = query_id.strip()
        prepared = self.input_manager.prepare_query(query)
        item = prepared.items[0]
        metadata = dict(item.metadata)
        metadata["query_id"] = query_id
        item = EmbeddingText(text=item.text, metadata=metadata)
        return self._generate(
            [item],
            "query",
            [query_id],
            [None],
        )

    def embed_batch(
        self,
        input_type: str,
        value: Union[str, Sequence[Union[Chunk, Mapping[str, Any], str]]],
        query_id: Optional[str] = None,
    ) -> GeneratedEmbeddingBatch:
        """Dispatch a query or chunk batch to its task-specific embedding path."""
        if input_type == "document":
            if isinstance(value, (str, bytes)):
                raise TypeError("document input must be a sequence of chunks")
            return self.embed_documents(value)
        if input_type == "query":
            if not isinstance(value, str):
                raise TypeError("query input must be a string")
            return self.embed_query(value, query_id=query_id)
        raise ValueError("input_type must be 'document' or 'query'")

    def _generate(
        self,
        items: Sequence[EmbeddingText],
        input_type: str,
        item_ids: List[str],
        document_ids: List[Optional[str]],
    ) -> GeneratedEmbeddingBatch:
        vector_batches = []
        expected_dimensions = self._expected_dimensions()
        for offset in range(0, len(items), self.batch_size):
            batch = items[offset:offset + self.batch_size]
            texts = [item.text for item in batch]
            vectors = self._encode(texts, task=input_type)
            self._validate_vectors(vectors, len(batch), expected_dimensions)
            if vector_batches and vectors.shape[1] != vector_batches[0].shape[1]:
                raise EmbeddingError(
                    "Embedding dimensions changed between generator batches"
                )
            vector_batches.append(vectors)

        dimensions = vector_batches[0].shape[1] if vector_batches else 0
        vectors = (
            np.vstack(vector_batches)
            if vector_batches
            else np.zeros((0, dimensions), dtype=np.float32)
        )
        return GeneratedEmbeddingBatch(
            input_type=input_type,
            vectors=vectors,
            ids=list(item_ids),
            document_ids=list(document_ids),
            metadata=[dict(item.metadata) for item in items],
            model_name=getattr(self.embedder, "model_name", None),
            model_revision=getattr(self.embedder, "revision", None),
        )

    def _encode(self, texts: Sequence[str], task: str) -> np.ndarray:
        method_name = {
            "document": "embed_documents",
            "query": "embed_queries",
        }.get(task)
        method = getattr(self.embedder, method_name, None) if method_name else None
        if callable(method):
            vectors = method(texts)
        else:
            vectors = self.embedder.embed(texts)
        try:
            return np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(
                "Embedding generator received non-numeric vectors"
            ) from exc

    def _expected_dimensions(self) -> Optional[int]:
        dimensions = getattr(self.embedder, "embedding_dimension", None)
        return dimensions if isinstance(dimensions, int) and dimensions > 0 else None

    @staticmethod
    def _validate_vectors(
        vectors: np.ndarray,
        expected_rows: int,
        expected_dimensions: Optional[int],
    ) -> None:
        if (
            vectors.ndim != 2
            or vectors.shape[0] != expected_rows
            or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()
        ):
            raise EmbeddingError(
                "Embedder returned invalid vector shape {}; expected ({}, dimensions)".format(
                    vectors.shape, expected_rows
                )
            )
        if (
            expected_dimensions is not None
            and vectors.shape[1] != expected_dimensions
        ):
            raise EmbeddingError(
                "Embedder returned {} dimensions; expected {}".format(
                    vectors.shape[1], expected_dimensions
                )
            )
