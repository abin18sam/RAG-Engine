"""Registry and lifecycle management for embedding models."""

from dataclasses import dataclass, field
import gc
import importlib.util
import logging
import threading
from typing import Callable, Dict, Mapping, Optional, Tuple

from .models import EmbeddingError

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "all-mpnet-base-v2"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
SENTENCE_TRANSFORMERS_PROVIDER = "sentence-transformers"
SUPPORTED_PROVIDERS = (SENTENCE_TRANSFORMERS_PROVIDER,)


@dataclass(frozen=True)
class EmbeddingModelConfig:
    provider: str = SENTENCE_TRANSFORMERS_PROVIDER
    model_name: Optional[str] = None
    dimensions: Optional[int] = None
    max_sequence_length: Optional[int] = None
    device: str = "auto"
    normalize_embeddings: bool = True
    version: Optional[str] = None
    overflow_strategy: str = "split"

    def __post_init__(self):
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ValueError("model provider cannot be empty")
        if self.model_name is not None and (
            not isinstance(self.model_name, str) or not self.model_name.strip()
        ):
            raise ValueError("model_name cannot be empty")
        if self.dimensions is not None and (
            not isinstance(self.dimensions, int)
            or isinstance(self.dimensions, bool)
            or self.dimensions <= 0
        ):
            raise ValueError("model dimensions must be greater than zero")
        if self.max_sequence_length is not None and (
            not isinstance(self.max_sequence_length, int)
            or isinstance(self.max_sequence_length, bool)
            or self.max_sequence_length <= 0
        ):
            raise ValueError("max_sequence_length must be greater than zero")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("model device cannot be empty")
        if not isinstance(self.normalize_embeddings, bool):
            raise ValueError("normalize_embeddings must be a boolean")
        if self.version is not None and (
            not isinstance(self.version, str) or not self.version.strip()
        ):
            raise ValueError("model version cannot be empty")
        if self.overflow_strategy not in ("split", "truncate", "reject"):
            raise ValueError(
                "overflow_strategy must be 'split', 'truncate', or 'reject'"
            )


def _default_model_registry() -> Dict[str, EmbeddingModelConfig]:
    return {
        DEFAULT_MODEL_ID: EmbeddingModelConfig(
            model_name=DEFAULT_EMBEDDING_MODEL,
            dimensions=768,
            max_sequence_length=384,
        )
    }


@dataclass
class EmbeddingSettings:
    active_model: str = DEFAULT_MODEL_ID
    models: Dict[str, EmbeddingModelConfig] = field(
        default_factory=_default_model_registry
    )

    def __post_init__(self):
        if (
            not isinstance(self.active_model, str)
            or not self.active_model.strip()
            or self.active_model != self.active_model.strip()
        ):
            raise ValueError("embedding.active_model cannot be empty")
        if not isinstance(self.models, Mapping) or not self.models:
            raise ValueError("embedding.models must be a non-empty mapping")

        normalized = {}
        for model_id, config in self.models.items():
            if (
                not isinstance(model_id, str)
                or not model_id.strip()
                or model_id != model_id.strip()
            ):
                raise ValueError("embedding model identifiers cannot be empty")
            if isinstance(config, Mapping):
                config = EmbeddingModelConfig(**dict(config))
            if not isinstance(config, EmbeddingModelConfig):
                raise TypeError(
                    "configuration for {!r} must be a mapping or "
                    "EmbeddingModelConfig".format(model_id)
                )
            normalized[model_id] = config
        if self.active_model not in normalized:
            raise ValueError(
                "Active embedding model {!r} is not registered".format(
                    self.active_model
                )
            )
        self.models = normalized

    @classmethod
    def from_mapping(cls, values: Mapping) -> "EmbeddingSettings":
        if not isinstance(values, Mapping):
            raise TypeError("embedding configuration must be a mapping")
        unknown = set(values) - {"active_model", "models"}
        if unknown:
            raise ValueError(
                "Unknown embedding configuration option(s): {}".format(
                    ", ".join(sorted(unknown))
                )
            )
        return cls(**dict(values))


@dataclass(frozen=True)
class ModelInitializationStatus:
    model_id: str
    state: str
    error: Optional[str] = None


@dataclass(frozen=True)
class ModelCompatibility:
    compatible: bool
    reasons: Tuple[str, ...] = ()


class ModelManager:
    """Register, load, select, switch, and unload embedding models."""

    def __init__(
        self,
        settings: Optional[EmbeddingSettings] = None,
        batch_size: int = 32,
        model_factory: Optional[Callable] = None,
        required_dimensions: Optional[int] = None,
    ):
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be greater than zero")
        if required_dimensions is not None and (
            not isinstance(required_dimensions, int)
            or isinstance(required_dimensions, bool)
            or required_dimensions <= 0
        ):
            raise ValueError("required_dimensions must be greater than zero")
        self.settings = settings or EmbeddingSettings()
        self.batch_size = batch_size
        self.required_dimensions = required_dimensions
        self._model_factory = model_factory or self._create_embedder
        self._loaded_models = {}
        self._states = {
            model_id: "registered" for model_id in self.settings.models
        }
        self._errors = {}
        self._lock = threading.RLock()

    @classmethod
    def from_legacy_model(
        cls,
        model_name: str,
        batch_size: int = 32,
        required_dimensions: Optional[int] = None,
    ) -> "ModelManager":
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if model_name == "custom":
            model_name = DEFAULT_EMBEDDING_MODEL
        model_id = (
            DEFAULT_MODEL_ID
            if model_name == DEFAULT_EMBEDDING_MODEL
            else model_name
        )
        known_default = model_name == DEFAULT_EMBEDDING_MODEL
        settings = EmbeddingSettings(
            active_model=model_id,
            models={
                model_id: EmbeddingModelConfig(
                    model_name=model_name,
                    dimensions=768 if known_default else None,
                    max_sequence_length=384 if known_default else None,
                )
            },
        )
        return cls(
            settings=settings,
            batch_size=batch_size,
            required_dimensions=required_dimensions,
        )

    @property
    def active_model_id(self) -> str:
        return self.settings.active_model

    def _resolve_model_id(self, model_id: Optional[str]) -> str:
        if model_id is None:
            return self.active_model_id
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id cannot be empty")
        return model_id

    def register_model(
        self,
        model_id: str,
        config: EmbeddingModelConfig,
        replace: bool = False,
    ) -> None:
        if (
            not isinstance(model_id, str)
            or not model_id.strip()
            or model_id != model_id.strip()
        ):
            raise ValueError("model_id cannot be empty")
        if isinstance(config, Mapping):
            config = EmbeddingModelConfig(**dict(config))
        if not isinstance(config, EmbeddingModelConfig):
            raise TypeError("config must be an EmbeddingModelConfig or mapping")
        with self._lock:
            if model_id in self.settings.models and not replace:
                raise ValueError("Embedding model {!r} is already registered".format(model_id))
            if model_id in self._loaded_models:
                self.unload_model(model_id)
            self.settings.models[model_id] = config
            self._states[model_id] = "registered"
            self._errors.pop(model_id, None)

    def select_model(self, model_id: str) -> None:
        compatibility = self.check_compatibility(
            model_id, required_dimensions=self.required_dimensions
        )
        if not compatibility.compatible:
            raise EmbeddingError(
                "Embedding model {!r} is incompatible: {}".format(
                    model_id, "; ".join(compatibility.reasons)
                )
            )
        with self._lock:
            self.settings.active_model = model_id
        LOGGER.info("Selected embedding model %s", model_id)

    def list_models(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self.settings.models))

    def load_model(self, model_id: Optional[str] = None):
        selected_id = self._resolve_model_id(model_id)
        config = self.get_model_config(selected_id)
        with self._lock:
            if selected_id in self._loaded_models:
                return self._loaded_models[selected_id]
            self._states[selected_id] = "loading"
            self._errors.pop(selected_id, None)
            try:
                model = self._model_factory(
                    selected_id, config, self.batch_size
                )
            except Exception as exc:
                self._states[selected_id] = "failed"
                self._errors[selected_id] = str(exc)
                LOGGER.exception("Could not load embedding model %s", selected_id)
                raise
            self._loaded_models[selected_id] = model
            self._states[selected_id] = "loaded"
            LOGGER.info("Loaded embedding model %s", selected_id)
            return model

    def request_model_load(self, model_id: Optional[str] = None):
        """Handle a caller's request to load a registered model."""
        return self.load_model(model_id)

    def get_active_model(self):
        return self.load_model(self.active_model_id)

    def switch_model(
        self, model_id: str, required_dimensions: Optional[int] = None
    ):
        if required_dimensions is None:
            required_dimensions = self.required_dimensions
        compatibility = self.check_compatibility(
            model_id, required_dimensions=required_dimensions
        )
        if not compatibility.compatible:
            raise EmbeddingError(
                "Embedding model {!r} is incompatible: {}".format(
                    model_id, "; ".join(compatibility.reasons)
                )
            )

        model = self.load_model(model_id)
        if required_dimensions is not None:
            actual_dimensions = self._get_model_dimensions(model)
            if actual_dimensions is None:
                actual_dimensions = self.get_model_config(model_id).dimensions
            if actual_dimensions is None:
                raise EmbeddingError(
                    "Cannot verify the output dimensions of embedding model {!r}".format(
                        model_id
                    )
                )
            if actual_dimensions != required_dimensions:
                raise EmbeddingError(
                    "Embedding model {!r} produces {} dimensions; the existing "
                    "index requires {}".format(
                        model_id, actual_dimensions, required_dimensions
                    )
                )
        self.select_model(model_id)
        return model

    def unload_model(self, model_id: Optional[str] = None) -> bool:
        selected_id = self._resolve_model_id(model_id)
        self.get_model_config(selected_id)
        with self._lock:
            model = self._loaded_models.pop(selected_id, None)
            if model is None:
                self._states[selected_id] = "unloaded"
                return False
            del model
            self._states[selected_id] = "unloaded"
            gc.collect()
            LOGGER.info("Unloaded embedding model %s", selected_id)
            return True

    def is_available(self, model_id: str) -> bool:
        """Check provider support and dependency installation without downloading."""
        config = self.get_model_config(model_id)
        with self._lock:
            if model_id in self._loaded_models:
                return True
        if config.provider not in SUPPORTED_PROVIDERS:
            return False
        try:
            return importlib.util.find_spec("sentence_transformers") is not None
        except (ImportError, ValueError):
            return False

    def get_model_config(
        self, model_id: Optional[str] = None
    ) -> EmbeddingModelConfig:
        selected_id = self._resolve_model_id(model_id)
        try:
            return self.settings.models[selected_id]
        except KeyError as exc:
            raise KeyError(
                "Embedding model {!r} is not registered".format(selected_id)
            ) from exc

    def get_model_version(self, model_id: Optional[str] = None) -> Optional[str]:
        return self.get_model_config(model_id).version

    def get_initialization_status(
        self, model_id: Optional[str] = None
    ) -> ModelInitializationStatus:
        selected_id = self._resolve_model_id(model_id)
        self.get_model_config(selected_id)
        with self._lock:
            return ModelInitializationStatus(
                model_id=selected_id,
                state=self._states.get(selected_id, "registered"),
                error=self._errors.get(selected_id),
            )

    def check_compatibility(
        self,
        model_id: str,
        required_dimensions: Optional[int] = None,
        required_max_sequence_length: Optional[int] = None,
    ) -> ModelCompatibility:
        if required_dimensions is not None and (
            not isinstance(required_dimensions, int)
            or isinstance(required_dimensions, bool)
            or required_dimensions <= 0
        ):
            raise ValueError("required_dimensions must be greater than zero")
        if (
            required_max_sequence_length is not None
            and (
                not isinstance(required_max_sequence_length, int)
                or isinstance(required_max_sequence_length, bool)
                or required_max_sequence_length <= 0
            )
        ):
            raise ValueError(
                "required_max_sequence_length must be greater than zero"
            )
        config = self.get_model_config(model_id)
        reasons = []
        if config.provider not in SUPPORTED_PROVIDERS:
            reasons.append(
                "provider {!r} is not supported".format(config.provider)
            )
        if required_dimensions is not None:
            if config.dimensions is None:
                reasons.append("model dimensions are not configured")
            elif config.dimensions != required_dimensions:
                reasons.append(
                    "model dimensions {} do not match required dimensions {}".format(
                        config.dimensions, required_dimensions
                    )
                )
        if required_max_sequence_length is not None:
            if config.max_sequence_length is None:
                reasons.append("maximum sequence length is not configured")
            elif config.max_sequence_length < required_max_sequence_length:
                reasons.append(
                    "model sequence limit {} is below required limit {}".format(
                        config.max_sequence_length, required_max_sequence_length
                    )
                )
        return ModelCompatibility(not reasons, tuple(reasons))

    def _create_embedder(
        self, model_id: str, config: EmbeddingModelConfig, batch_size: int
    ):
        if config.provider != SENTENCE_TRANSFORMERS_PROVIDER:
            raise EmbeddingError(
                "Embedding provider {!r} is not supported".format(config.provider)
            )
        from .embeddings import SentenceTransformerEmbedder

        model_name = config.model_name or model_id
        return SentenceTransformerEmbedder(
            model_name=model_name,
            device=None if config.device == "auto" else config.device,
            batch_size=batch_size,
            max_seq_length=config.max_sequence_length,
            overflow_strategy=config.overflow_strategy,
            normalize_embeddings=config.normalize_embeddings,
            expected_dimensions=config.dimensions,
            revision=config.version,
        )

    @staticmethod
    def _get_model_dimensions(model) -> Optional[int]:
        dimensions = getattr(model, "embedding_dimension", None)
        if dimensions is not None:
            return dimensions
        sentence_model = getattr(model, "model", None)
        get_dimension = getattr(
            sentence_model, "get_sentence_embedding_dimension", None
        )
        if get_dimension is None:
            return None
        return get_dimension()
