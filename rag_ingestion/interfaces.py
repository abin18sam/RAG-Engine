"""Backend contracts so embedders and vector stores can be replaced."""

from typing import List, Protocol, Sequence

import numpy as np

from .models import Chunk, Hit


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one vector row per input text."""


class VectorStore(Protocol):
    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Add chunk/vector pairs to the index."""

    def add_and_save(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Add a complete batch and persist it as one operation."""

    def search(self, vector: np.ndarray, k: int) -> List[Hit]:
        """Return up to k nearest chunks."""

    def delete_source(self, source: str) -> None:
        """Remove chunks originating from source."""

    def save(self) -> None:
        """Persist the index."""
