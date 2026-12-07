"""Validated configuration loaded from YAML and/or environment variables."""

import os
import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .model_manager import EmbeddingSettings

DEFAULT_CHUNK_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", " ", "")


@dataclass
class IngestionConfig:
    data_dir: Path = Path("data")
    index_path: Path = Path("storage") / "rag_index.npz"
    chunk_size: int = 800
    chunk_overlap: int = 120
    chunk_separators: List[str] = field(
        default_factory=lambda: list(DEFAULT_CHUNK_SEPARATORS)
    )
    embedding_batch_size: int = 64
    embed_model: str = "hash"
    embedding: Optional[EmbeddingSettings] = None
    llm_model: str = ""
    api_base_url: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    top_k: int = 5
    max_retries: int = 3
    backoff_seconds: float = 0.5
    ocr_scanned_pdfs: bool = False
    ocr_language: str = "eng"
    log_level: str = "INFO"

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        self.index_path = Path(self.index_path)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be between zero and chunk_size - 1")
        if not isinstance(self.chunk_separators, (list, tuple)) or not self.chunk_separators:
            raise ValueError("chunk_separators must be a non-empty list of strings")
        if any(not isinstance(separator, str) for separator in self.chunk_separators):
            raise ValueError("chunk_separators must contain only strings")
        if any(not separator for separator in self.chunk_separators[:-1]):
            raise ValueError("an empty chunk separator is only allowed as the final fallback")
        self.chunk_separators = list(self.chunk_separators)
        if self.chunk_separators[-1]:
            self.chunk_separators.append("")
        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size must be greater than zero")
        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least one")
        if self.backoff_seconds < 0:
            raise ValueError("backoff_seconds cannot be negative")
        if not self.embed_model.strip():
            raise ValueError("embed_model cannot be empty")
        if isinstance(self.embedding, Mapping):
            self.embedding = EmbeddingSettings.from_mapping(self.embedding)
        elif self.embedding is not None and not isinstance(
            self.embedding, EmbeddingSettings
        ):
            raise TypeError("embedding must be a mapping or EmbeddingSettings")
        if not self.api_key_env.strip():
            raise ValueError("api_key_env cannot be empty")
        if self.log_level.upper() not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError("log_level must be a standard logging level")
        self.log_level = self.log_level.upper()

    @classmethod
    def from_yaml(
        cls, path: str, environ: Optional[Mapping[str, str]] = None
    ) -> "IngestionConfig":
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "YAML configuration requires PyYAML; install it with `pip install PyYAML`"
            ) from exc

        config_path = Path(path)
        try:
            with config_path.open("r", encoding="utf-8") as config_file:
                values = yaml.safe_load(config_file) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError("Could not read configuration file {!s}: {}".format(config_path, exc)) from exc
        if not isinstance(values, dict):
            raise ValueError("The YAML configuration must contain a mapping at its root")
        return cls.from_mapping(values, environ=environ)

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "IngestionConfig":
        return cls.from_mapping({}, environ=environ)

    @classmethod
    def from_mapping(
        cls, values: Mapping[str, Any], environ: Optional[Mapping[str, str]] = None
    ) -> "IngestionConfig":
        valid = {item.name: item.type for item in fields(cls)}
        unknown = set(values) - set(valid)
        if unknown:
            raise ValueError("Unknown configuration option(s): {}".format(", ".join(sorted(unknown))))

        merged: Dict[str, Any] = dict(values)
        env = os.environ if environ is None else environ
        for name in valid:
            if name == "embedding":
                continue
            env_name = "RAG_" + name.upper()
            if env_name in env:
                merged[name] = env[env_name]

        active_model_env = env.get("RAG_EMBEDDING_ACTIVE_MODEL")
        if active_model_env is not None:
            current_embedding = merged.get("embedding")
            if current_embedding is None:
                current_embedding = EmbeddingSettings()
            elif isinstance(current_embedding, Mapping):
                current_embedding = EmbeddingSettings.from_mapping(
                    current_embedding
                )
            if not isinstance(current_embedding, EmbeddingSettings):
                raise TypeError(
                    "embedding must be a mapping or EmbeddingSettings"
                )
            merged["embedding"] = EmbeddingSettings(
                active_model=active_model_env,
                models=dict(current_embedding.models),
            )

        for name, value in list(merged.items()):
            if value is None:
                continue
            if name in ("data_dir", "index_path"):
                merged[name] = Path(value)
            elif name in ("chunk_size", "chunk_overlap", "embedding_batch_size", "top_k", "max_retries"):
                try:
                    merged[name] = int(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError("{} must be an integer".format(name)) from exc
            elif name == "backoff_seconds":
                try:
                    merged[name] = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError("{} must be a number".format(name)) from exc
            elif name == "chunk_separators" and isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    parsed = [separator.strip() for separator in value.split(",")]
                if not isinstance(parsed, list):
                    raise ValueError("chunk_separators must be a list of strings")
                merged[name] = parsed
            elif name == "embedding" and isinstance(value, Mapping):
                merged[name] = EmbeddingSettings.from_mapping(value)
            elif name == "ocr_scanned_pdfs":
                if isinstance(value, bool):
                    continue
                normalized = str(value).strip().lower()
                if normalized not in ("true", "false", "1", "0", "yes", "no"):
                    raise ValueError("ocr_scanned_pdfs must be a boolean")
                merged[name] = normalized in ("true", "1", "yes")
        return cls(**merged)
