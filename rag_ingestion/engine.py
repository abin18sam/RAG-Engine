"""RAG ingestion, retrieval, and optional generation orchestration."""

import hashlib
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .chunking import chunk_json_document
from .cleaning import clean_text, normalized_content
from .chunk_manager import ChunkManager
from .config import IngestionConfig
from .interfaces import Embedder, VectorStore
from .loaders import load_document
from .models import (
    Document,
    EmbeddingError,
    EmptyDocumentError,
    Hit,
    LLMError,
)
from .model_manager import ModelManager
from .retry import retry_call
from .store import NumpyStore

LOGGER = logging.getLogger(__name__)
DEFAULT_SYSTEM_PROMPT = (
    "Answer using only the supplied context. If the context does not contain the answer, "
    "say you don't know. Cite sources using the supplied [number] labels."
)
Messages = List[Dict[str, str]]
LLM = Callable[[Messages], str]


def configure_logging(level: str = "INFO") -> None:
    """Configure the package's standard-library logger."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


class RAGEngine:
    @classmethod
    def from_config(
        cls,
        config: IngestionConfig,
        embedder: Optional[Embedder] = None,
        store: Optional[VectorStore] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> "RAGEngine":
        if store is None:
            store = NumpyStore(str(config.index_path))
        model_manager = None
        if embedder is None:
            required_dimensions = (
                int(store.vectors.shape[1])
                if isinstance(store, NumpyStore) and store.chunks
                else None
            )
            if config.embedding is not None:
                model_manager = ModelManager(
                    settings=config.embedding,
                    batch_size=config.embedding_batch_size,
                    required_dimensions=required_dimensions,
                )
            else:
                model_manager = ModelManager.from_legacy_model(
                    config.embed_model,
                    batch_size=config.embedding_batch_size,
                    required_dimensions=required_dimensions,
                )
            if isinstance(store, NumpyStore):
                model_id = model_manager.active_model_id
                model_version = model_manager.get_model_version(model_id)
                if store.chunks:
                    if store.embedding_model_id is None:
                        raise EmbeddingError(
                            "The existing index does not record its embedding model; "
                            "re-embed it with the configured model before using it"
                        )
                    if (
                        store.embedding_model_id != model_id
                        or store.embedding_model_version != model_version
                    ):
                        raise EmbeddingError(
                            "Configured embedding model {!r} (version {!r}) does not "
                            "match the existing index model {!r} (version {!r}); "
                            "re-embed the index before switching".format(
                                model_id,
                                model_version,
                                store.embedding_model_id,
                                store.embedding_model_version,
                            )
                        )
                    compatibility = model_manager.check_compatibility(
                        model_id,
                        required_dimensions=store.vectors.shape[1],
                    )
                    if not compatibility.compatible:
                        raise EmbeddingError(
                            "Configured embedding model is incompatible with the existing "
                            "index: {}".format("; ".join(compatibility.reasons))
                        )
                else:
                    store.set_embedding_model(model_id, model_version)
            embedder = model_manager.load_model()
        return cls(
            embedder,
            store,
            config,
            system_prompt=system_prompt,
            model_manager=model_manager,
        )

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        config: Optional[IngestionConfig] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        reranker: Optional[Callable[[str, List[Hit]], List[Hit]]] = None,
        model_manager: Optional[ModelManager] = None,
    ):
        self.config = config or IngestionConfig()
        self._embedder = None if model_manager is not None else embedder
        self.model_manager = model_manager
        self.store = store
        self.system_prompt = system_prompt
        self.reranker = reranker
        self.chunk_manager = ChunkManager(self.config.chunk_size)
        self.logger = logging.getLogger("rag_ingestion.engine")

    @property
    def embedder(self) -> Embedder:
        if self.model_manager is not None:
            self._validate_active_model_index()
            return self.model_manager.get_active_model()
        if self._embedder is None:
            raise RuntimeError("The engine has no active embedder")
        return self._embedder

    def switch_embedding_model(self, model_id: str) -> Embedder:
        if self.model_manager is None:
            raise RuntimeError(
                "This engine was initialized with a custom embedder and has no model manager"
            )
        if isinstance(self.store, NumpyStore) and self.store.chunks:
            target_version = self.model_manager.get_model_version(model_id)
            if (
                self.store.embedding_model_id != model_id
                or self.store.embedding_model_version != target_version
            ):
                raise EmbeddingError(
                    "Cannot switch embedding models while the index contains vectors; "
                    "re-embed the index with the selected model"
                )
        dimensions = self._existing_index_dimensions()
        model = self.model_manager.switch_model(
            model_id, required_dimensions=dimensions
        )
        if isinstance(self.store, NumpyStore) and not self.store.chunks:
            self.store.set_embedding_model(
                model_id, self.model_manager.get_model_version(model_id)
            )
        return model

    def unload_embedding_model(self, model_id: Optional[str] = None) -> bool:
        if self.model_manager is None:
            raise RuntimeError(
                "This engine was initialized with a custom embedder and has no model manager"
            )
        return self.model_manager.unload_model(model_id)

    def _existing_index_dimensions(self) -> Optional[int]:
        if isinstance(self.store, NumpyStore) and self.store.chunks:
            return int(self.store.vectors.shape[1])
        return None

    def _validate_active_model_index(self) -> None:
        if (
            self.model_manager is None
            or not isinstance(self.store, NumpyStore)
            or not self.store.chunks
        ):
            return
        model_id = self.model_manager.active_model_id
        model_version = self.model_manager.get_model_version(model_id)
        if (
            self.store.embedding_model_id != model_id
            or self.store.embedding_model_version != model_version
        ):
            raise EmbeddingError(
                "The active embedding model does not match the model used by the "
                "existing index; re-embed the index before switching"
            )

    def ingest_text(
        self, text: str, source: str = "text", metadata: Optional[Dict] = None
    ) -> int:
        text = clean_text(text)
        if not text:
            raise EmptyDocumentError("Cannot ingest empty text")
        return self.ingest_documents([Document(text=text, source=source, metadata=metadata or {})])

    def ingest_paths(self, paths: Sequence[str]) -> int:
        documents = [load_document(path, self.config) for path in paths]
        return self.ingest_documents(documents)

    def ingest_directory(self, directory: Optional[str] = None, recursive: bool = True) -> int:
        root = Path(directory) if directory is not None else self.config.data_dir
        if not root.exists():
            raise ValueError("Ingestion directory does not exist: {!s}".format(root))
        if not root.is_dir():
            raise ValueError("Ingestion path is not a directory: {!s}".format(root))
        candidates = root.rglob("*") if recursive else root.iterdir()
        supported = {".txt", ".md", ".markdown", ".pdf", ".docx", ".html", ".htm", ".csv"}
        paths = sorted(
            (path for path in candidates if path.is_file() and path.suffix.lower() in supported),
            key=lambda path: str(path).lower(),
        )
        return self.ingest_paths([str(path) for path in paths])

    def ingest_documents(self, documents: Sequence[Document]) -> int:
        prepared = []
        seen_documents = set()
        seen_chunks = set()
        for document in documents:
            if not isinstance(document, Document):
                raise TypeError("documents must contain Document instances")
            text = clean_text(document.text)
            if not text:
                raise EmptyDocumentError("No text to ingest from {!r}".format(document.source))
            document_hash = hashlib.sha256(normalized_content(text).encode("utf-8")).hexdigest()
            if document_hash in seen_documents:
                self.logger.info("Skipping duplicate document from %s", document.source)
                continue
            seen_documents.add(document_hash)
            document.text = text

            pieces = chunk_json_document(
                document.to_json(),
                self.config.chunk_size,
                self.config.chunk_overlap,
                self.config.chunk_separators,
            )
            prepared.extend(
                self.chunk_manager.create_chunks(document, pieces, seen_chunks)
            )

        if not prepared:
            self.logger.info("No new chunks to ingest")
            return 0

        vector_batches = []
        dimension = None
        for offset in range(0, len(prepared), self.config.embedding_batch_size):
            batch = prepared[offset:offset + self.config.embedding_batch_size]
            try:
                vectors = self._embed_texts([chunk.text for chunk in batch])
            except Exception as exc:
                raise EmbeddingError(
                    "Embedding failed for chunk batch starting at {}".format(offset)
                ) from exc
            if dimension is not None and vectors.shape[1] != dimension:
                raise EmbeddingError("Embedding dimension changed between batches")
            dimension = vectors.shape[1]
            vector_batches.append(vectors)

        vectors = np.vstack(vector_batches)
        try:
            if self.model_manager is not None and isinstance(
                self.store, NumpyStore
            ):
                model_id = self.model_manager.active_model_id
                self.store.add_and_save(
                    prepared,
                    vectors,
                    embedding_model_id=model_id,
                    embedding_model_version=self.model_manager.get_model_version(
                        model_id
                    ),
                )
            else:
                self.store.add_and_save(prepared, vectors)
        except Exception:
            self.logger.exception("Failed to add or persist the ingestion batch")
            raise
        if self.model_manager is not None:
            dimensions = self._existing_index_dimensions()
            if dimensions is not None:
                self.model_manager.required_dimensions = dimensions
        self.logger.info("Ingested %d chunk(s) from %d document(s)", len(prepared), len(documents))
        return len(prepared)

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Hit]:
        query = clean_text(query)
        if not query:
            raise ValueError("query cannot be empty")
        count = self.config.top_k if k is None else k
        if count <= 0:
            raise ValueError("k must be greater than zero")
        try:
            query_vectors = self._embed_texts([query])
        except Exception as exc:
            raise EmbeddingError("Could not embed retrieval query") from exc
        fetch_count = count * 4 if self.reranker else count
        hits = self.store.search(query_vectors[0], fetch_count)
        if self.reranker:
            hits = self.reranker(query, hits)
        return hits[:count]

    def _embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        vectors = retry_call(
            lambda: self.embedder.embed(texts),
            max_retries=self.config.max_retries,
            backoff_seconds=self.config.backoff_seconds,
            logger=self.logger,
            operation_name="embedding request",
        )
        try:
            vectors = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise EmbeddingError("Embedder returned values that are not numeric") from exc
        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(texts)
            or vectors.shape[1] == 0
        ):
            raise EmbeddingError(
                "Embedder returned shape {}; expected ({}, dimensions)".format(
                    vectors.shape, len(texts)
                )
            )
        if not np.isfinite(vectors).all():
            raise EmbeddingError("Embedder returned NaN or infinite values")
        return vectors

    @staticmethod
    def _context(hits: Sequence[Hit]) -> str:
        return "\n\n".join(
            "[{}] (source: {})\n{}".format(
                index, hit.chunk.metadata.get("source", "unknown"), hit.chunk.text
            )
            for index, hit in enumerate(hits, 1)
        )

    def context(self, query: str, k: Optional[int] = None) -> str:
        return self._context(self.retrieve(query, k))

    def build_messages(self, query: str, k: Optional[int] = None) -> Messages:
        hits = self.retrieve(query, k)
        return self._build_messages(query, hits)

    def _build_messages(self, query: str, hits: Sequence[Hit]) -> Messages:
        return [
            {
                "role": "system",
                "content": "{}\n\nContext:\n{}".format(
                    self.system_prompt, self._context(hits)
                ),
            },
            {"role": "user", "content": query},
        ]

    def answer(self, query: str, llm: LLM, k: Optional[int] = None) -> Dict:
        hits = self.retrieve(query, k)
        try:
            answer_text = retry_call(
                lambda: llm(self._build_messages(query, hits)),
                max_retries=self.config.max_retries,
                backoff_seconds=self.config.backoff_seconds,
                logger=self.logger,
                operation_name="LLM request",
            )
        except Exception as exc:
            raise LLMError("LLM request failed after configured retries") from exc
        if not isinstance(answer_text, str) or not answer_text.strip():
            raise LLMError("LLM returned an empty or invalid response")
        return {
            "answer": answer_text,
            "sources": [
                {
                    "source": hit.chunk.metadata.get("source", "unknown"),
                    "score": round(hit.score, 3),
                    "text": hit.chunk.text,
                }
                for hit in hits
            ],
        }

    def wrap(self, llm: LLM) -> Callable[[str], str]:
        return lambda query: self.answer(query, llm)["answer"]
