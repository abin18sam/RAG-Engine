"""Document ingestion and retrieval utilities for small RAG applications."""

from .config import IngestionConfig
from .input_manager import EmbeddingBatch, EmbeddingText, InputManager
from .input_validator import InputValidator
from .chunk_manager import ChunkManager
from .embedding_generator import EmbeddingGenerator, GeneratedEmbeddingBatch
from .embedding_validator import (
    EmbeddingValidationError,
    EmbeddingValidationReport,
    EmbeddingValidator,
)
from .vector_processor import VectorProcessor
from .batch_processor import (
    BatchProcessingError,
    BatchProcessingResult,
    BatchProgress,
    BatchProcessor,
    FailedBatch,
)
from .embeddings import SentenceTransformerEmbedder
from .engine import RAGEngine
from .interfaces import Embedder, VectorStore
from .loaders import load_document
from .models import Chunk, Document, Hit
from .model_manager import (
    EmbeddingModelConfig,
    EmbeddingSettings,
    ModelCompatibility,
    ModelInitializationStatus,
    ModelManager,
)
from .model_loader import LoadedEmbeddingModel, ModelLoader, ModelLoadStatus
from .semantic_search import SemanticSearch
from .store import NumpyStore
from .tokenizer_engine import TokenizedBatch, TokenizerEngine

__all__ = [
    "Chunk",
    "ChunkManager",
    "Document",
    "EmbeddingModelConfig",
    "EmbeddingSettings",
    "Embedder",
    "EmbeddingGenerator",
    "GeneratedEmbeddingBatch",
    "EmbeddingValidationError",
    "EmbeddingValidationReport",
    "EmbeddingValidator",
    "VectorProcessor",
    "BatchProcessingError",
    "BatchProcessingResult",
    "BatchProgress",
    "BatchProcessor",
    "FailedBatch",
    "Hit",
    "IngestionConfig",
    "EmbeddingBatch",
    "EmbeddingText",
    "InputManager",
    "InputValidator",
    "NumpyStore",
    "ModelCompatibility",
    "ModelInitializationStatus",
    "ModelManager",
    "LoadedEmbeddingModel",
    "ModelLoader",
    "ModelLoadStatus",
    "RAGEngine",
    "SemanticSearch",
    "SentenceTransformerEmbedder",
    "TokenizedBatch",
    "TokenizerEngine",
    "VectorStore",
    "load_document",
]
