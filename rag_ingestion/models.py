"""Shared data types and explicit ingestion errors."""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


class IngestionError(Exception):
    """Base error for invalid documents or ingestion failures."""


class EmptyDocumentError(IngestionError):
    """Raised when a source has no extractable text."""


class MissingDependencyError(IngestionError):
    """Raised when an optional document loader dependency is unavailable."""


class EmbeddingError(IngestionError):
    """Raised when an embedding request fails or returns invalid data."""


class LLMError(IngestionError):
    """Raised when an LLM request fails or returns invalid data."""


class IndexPersistenceError(IngestionError):
    """Raised when the index cannot be saved or loaded."""


@dataclass
class Document:
    text: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_json(self, indent: int = 2) -> str:
        """Return the parsed document as JSON without changing its text payload."""
        return json.dumps(
            {
                "source": self.source,
                "text": self.text,
                "metadata": self.metadata,
            },
            ensure_ascii=False,
            indent=indent,
        )


@dataclass
class Chunk:
    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    position: int = 0
    previous_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    section_title: Optional[str] = None


@dataclass
class Hit:
    chunk: Chunk
    score: float
