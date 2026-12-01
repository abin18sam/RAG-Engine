"""Semantic search facade independent of any particular embedding provider."""

from typing import List, Optional, Sequence

from .config import IngestionConfig
from .interfaces import Embedder, VectorStore
from .models import Hit
from .store import NumpyStore


class SemanticSearch:
    """Ingest text or files and search them using a caller-supplied embedder."""

    def __init__(
        self,
        embedder: Embedder,
        config: Optional[IngestionConfig] = None,
        store: Optional[VectorStore] = None,
    ):
        from .engine import RAGEngine

        if embedder is None:
            raise ValueError("SemanticSearch requires an embedding implementation")
        self.config = config or IngestionConfig()
        self.store = store if store is not None else NumpyStore(str(self.config.index_path))
        self.engine = RAGEngine(embedder, self.store, self.config)

    def add_text(self, text: str, source: str = "text", metadata=None) -> int:
        return self.engine.ingest_text(text, source=source, metadata=metadata)

    def add_files(self, paths: Sequence[str]) -> int:
        return self.engine.ingest_paths(paths)

    def search(self, query: str, k: Optional[int] = None) -> List[Hit]:
        return self.engine.retrieve(query, k)
