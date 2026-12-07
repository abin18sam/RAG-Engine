"""NumPy cosine-similarity store with atomic on-disk persistence."""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .models import Chunk, Hit, IndexPersistenceError

LOGGER = logging.getLogger(__name__)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
    if not np.isfinite(vectors).all():
        raise ValueError("vectors must contain only finite numbers")
    return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10)


class NumpyStore:
    def __init__(self, path: Optional[str] = None):
        self.path = Path(path) if path else None
        self.chunks: List[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.embedding_model_id: Optional[str] = None
        self.embedding_model_version: Optional[str] = None
        if self.path and self.path.exists():
            self._load()

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("vectors must have one row per chunk")
        if vectors.shape[1] == 0:
            raise ValueError("vectors must have at least one dimension")
        normalized = _normalize(vectors)
        if self.chunks and normalized.shape[1] != self.vectors.shape[1]:
            raise ValueError("embedding dimension does not match the existing index")

        known = {chunk.id for chunk in self.chunks}
        keep = []
        for index, chunk in enumerate(chunks):
            if chunk.id not in known:
                keep.append(index)
                known.add(chunk.id)
        if not keep:
            return
        new_chunks = [chunks[index] for index in keep]
        new_vectors = normalized[keep]
        self.chunks.extend(new_chunks)
        self.vectors = (
            new_vectors if self.vectors.size == 0 else np.vstack((self.vectors, new_vectors))
        )

    def add_and_save(
        self,
        chunks: Sequence[Chunk],
        vectors: np.ndarray,
        embedding_model_id: Optional[str] = None,
        embedding_model_version: Optional[str] = None,
    ) -> None:
        previous_chunks = list(self.chunks)
        previous_vectors = self.vectors
        previous_model_id = self.embedding_model_id
        previous_model_version = self.embedding_model_version
        try:
            if embedding_model_id is not None:
                self.set_embedding_model(
                    embedding_model_id, embedding_model_version
                )
            self.add(chunks, vectors)
            self.save()
        except Exception:
            self.chunks = previous_chunks
            self.vectors = previous_vectors
            self.embedding_model_id = previous_model_id
            self.embedding_model_version = previous_model_version
            raise

    def set_embedding_model(
        self, model_id: str, version: Optional[str] = None
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("embedding model ID cannot be empty")
        if version is not None and (
            not isinstance(version, str) or not version.strip()
        ):
            raise ValueError("embedding model version cannot be empty")
        self.embedding_model_id = model_id
        self.embedding_model_version = version

    def search(self, vector: np.ndarray, k: int) -> List[Hit]:
        if k <= 0:
            raise ValueError("k must be greater than zero")
        if not self.chunks:
            return []
        query = _normalize(vector)
        if query.shape[0] != 1 or query.shape[1] != self.vectors.shape[1]:
            raise ValueError(
                "query vector must have shape ({},)".format(self.vectors.shape[1])
            )
        scores = self.vectors @ query[0]
        count = min(k, len(scores))
        if count < len(scores):
            indexes = np.argpartition(-scores, count - 1)[:count]
            indexes = indexes[np.argsort(-scores[indexes], kind="stable")]
        else:
            indexes = np.argsort(-scores, kind="stable")
        return [Hit(self.chunks[index], float(scores[index])) for index in indexes]

    def delete_source(self, source: str) -> None:
        keep = [index for index, chunk in enumerate(self.chunks) if chunk.metadata.get("source") != source]
        self.chunks = [self.chunks[index] for index in keep]
        self.vectors = (
            self.vectors[keep]
            if keep
            else np.zeros((0, 0), dtype=np.float32)
        )

    def save(self) -> None:
        if self.path is None:
            return
        temporary_path = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            metadata = [
                {
                    "id": chunk.id,
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "position": chunk.position,
                    "previous_chunk_id": chunk.previous_chunk_id,
                    "next_chunk_id": chunk.next_chunk_id,
                    "section_title": chunk.section_title,
                }
                for chunk in self.chunks
            ]
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=self.path.name + ".",
                suffix=".tmp",
                dir=str(self.path.parent),
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                np.savez_compressed(
                    temporary,
                    vectors=self.vectors,
                    metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                    embedding_model_id=np.asarray(
                        self.embedding_model_id or ""
                    ),
                    embedding_model_version=np.asarray(
                        self.embedding_model_version or ""
                    ),
                )
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(str(temporary_path), str(self.path))
            LOGGER.info("Saved vector index to %s", self.path)
        except Exception as exc:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except OSError:
                    LOGGER.warning("Could not remove temporary index file %s", temporary_path)
            raise IndexPersistenceError("Could not atomically save index {!s}: {}".format(self.path, exc)) from exc

    def _load(self) -> None:
        try:
            with np.load(str(self.path), allow_pickle=False) as archive:
                vectors = np.asarray(archive["vectors"], dtype=np.float32)
                metadata = json.loads(str(archive["metadata"].item()))
                model_id = (
                    str(archive["embedding_model_id"].item())
                    if "embedding_model_id" in archive
                    else ""
                )
                model_version = (
                    str(archive["embedding_model_version"].item())
                    if "embedding_model_version" in archive
                    else ""
                )
            if vectors.ndim != 2 or vectors.shape[0] != len(metadata):
                raise ValueError("index metadata and vectors have inconsistent dimensions")
            chunks = [Chunk(**item) for item in metadata]
            if not np.isfinite(vectors).all():
                raise ValueError("index contains NaN or infinite vectors")
            self.vectors = vectors
            self.chunks = chunks
            self.embedding_model_id = model_id or None
            self.embedding_model_version = model_version or None
        except Exception as exc:
            raise IndexPersistenceError("Could not load index {!s}: {}".format(self.path, exc)) from exc
