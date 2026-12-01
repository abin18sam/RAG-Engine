"""Document ingestion and retrieval utilities for small RAG applications."""

from .config import IngestionConfig
from .embeddings import SentenceTransformerEmbedder
from .engine import RAGEngine
from .interfaces import Embedder, VectorStore
from .loaders import load_document
from .models import Chunk, Document, Hit
from .semantic_search import SemanticSearch
from .store import NumpyStore

__all__ = [
    "Chunk",
    "Document",
    "Embedder",
    "Hit",
    "IngestionConfig",
    "NumpyStore",
    "RAGEngine",
    "SemanticSearch",
    "SentenceTransformerEmbedder",
    "VectorStore",
    "load_document",
]
