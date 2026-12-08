"""Pretrained embedding model initialization and device management."""

from dataclasses import dataclass
import os
from typing import Any, Callable, Dict, Optional

from .models import EmbeddingError, MissingDependencyError


@dataclass(frozen=True)
class ModelLoadStatus:
    model_name: str
    ready: bool
    state: str
    requested_device: str
    selected_device: str
    cpu_available: bool
    gpu_available: bool
    dimensions: Optional[int] = None
    max_sequence_length: Optional[int] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class LoadedEmbeddingModel:
    model: Any
    tokenizer: Any
    status: ModelLoadStatus
    configuration: Dict[str, object]


class ModelLoader:
    """Load and cache a pretrained Sentence Transformer model once."""

    def __init__(
        self,
        model_factory: Optional[Callable] = None,
        tokenizer_factory: Optional[Callable] = None,
        torch_module: Optional[Any] = None,
    ):
        self._model_factory = model_factory
        self._tokenizer_factory = tokenizer_factory
        self._torch: Any = torch_module
        self._torch_unavailable = False
        self._cache: Dict[str, LoadedEmbeddingModel] = {}
        self._statuses: Dict[str, ModelLoadStatus] = {}

    def load(
        self,
        model_name: str,
        device: Optional[str] = None,
        revision: Optional[str] = None,
        max_sequence_length: Optional[int] = None,
        expected_dimensions: Optional[int] = None,
        associated_tokenizer: Optional[object] = None,
    ) -> LoadedEmbeddingModel:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name cannot be empty")
        if max_sequence_length is not None and (
            not isinstance(max_sequence_length, int)
            or isinstance(max_sequence_length, bool)
            or max_sequence_length <= 0
        ):
            raise ValueError("max_sequence_length must be greater than zero")
        if expected_dimensions is not None and (
            not isinstance(expected_dimensions, int)
            or isinstance(expected_dimensions, bool)
            or expected_dimensions <= 0
        ):
            raise ValueError("expected_dimensions must be greater than zero")

        cpu_available, gpu_available, gpu_device = self.detect_hardware()
        if device is not None and not isinstance(device, str):
            raise TypeError("device must be a string or None")
        requested_device = "auto" if device is None else device.strip().lower()
        if not requested_device:
            raise ValueError("device cannot be empty")
        selected_device = self.resolve_device(
            requested_device,
            cpu_available=cpu_available,
            gpu_available=gpu_available,
            gpu_device=gpu_device,
        )

        cache_key = "{}|{}|{}".format(
            model_name,
            revision or "",
            selected_device,
        ) + "|{}|{}".format(max_sequence_length, expected_dimensions)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            model = self._load_model(
                model_name,
                selected_device,
                revision,
            )
            to_method = getattr(model, "to", None)
            if callable(to_method):
                moved_model = to_method(selected_device)
                if moved_model is not None:
                    model = moved_model
            tokenizer = associated_tokenizer or self._load_tokenizer(
                model_name, model, revision
            )
            model_max_length = getattr(model, "max_seq_length", None)
            if model_max_length is None:
                model_max_length = max_sequence_length
            if (
                max_sequence_length is not None
                and model_max_length is not None
                and max_sequence_length > model_max_length
            ):
                raise ValueError(
                    "max_sequence_length cannot exceed the initialized model "
                    "limit of {}".format(model_max_length)
                )
            initialized_max_length = (
                max_sequence_length
                if max_sequence_length is not None
                else model_max_length
            )
            dimensions = self._verify_dimensions(
                model,
                expected_dimensions,
            )
        except Exception as exc:
            status = ModelLoadStatus(
                model_name=model_name,
                ready=False,
                state="failed",
                requested_device=requested_device,
                selected_device=selected_device,
                cpu_available=cpu_available,
                gpu_available=gpu_available,
                dimensions=None,
                max_sequence_length=max_sequence_length,
                error=str(exc),
            )
            self._statuses[cache_key] = status
            if isinstance(exc, (EmbeddingError, MissingDependencyError, ValueError)):
                raise
            raise EmbeddingError(
                "Could not initialize embedding model {!r}: {}".format(
                    model_name, exc
                )
            ) from exc

        status = ModelLoadStatus(
            model_name=model_name,
            ready=True,
            state="ready",
            requested_device=requested_device,
            selected_device=selected_device,
            cpu_available=cpu_available,
            gpu_available=gpu_available,
            dimensions=dimensions,
            max_sequence_length=initialized_max_length,
        )
        configuration = {
            "model_name": model_name,
            "revision": revision,
            "requested_device": requested_device,
            "selected_device": selected_device,
            "dimensions": dimensions,
            "max_sequence_length": initialized_max_length,
        }
        loaded = LoadedEmbeddingModel(
            model=model,
            tokenizer=tokenizer,
            status=status,
            configuration=configuration,
        )
        self._statuses[cache_key] = status
        self._cache[cache_key] = loaded
        return loaded

    def unload(self, model_name: Optional[str] = None) -> int:
        removed = 0
        for key in list(self._cache):
            if model_name is None or key.startswith(model_name + "|"):
                del self._cache[key]
                removed += 1
        if model_name is None:
            self._statuses.clear()
        else:
            for key in list(self._statuses):
                if key.startswith(model_name + "|"):
                    del self._statuses[key]
        return removed

    def get_status(
        self,
        model_name: str,
        device: Optional[str] = None,
        revision: Optional[str] = None,
    ) -> Optional[ModelLoadStatus]:
        cpu_available, gpu_available, gpu_device = self.detect_hardware()
        if device is not None and not isinstance(device, str):
            raise TypeError("device must be a string or None")
        requested = "auto" if device is None else device.strip().lower()
        try:
            selected = self.resolve_device(
                requested,
                cpu_available=cpu_available,
                gpu_available=gpu_available,
                gpu_device=gpu_device,
            )
        except (ValueError, EmbeddingError):
            selected = requested
        key = "{}|{}|{}".format(model_name, revision or "", selected)
        matching = [
            status
            for cache_key, status in self._statuses.items()
            if cache_key.startswith(key + "|")
        ]
        if matching:
            return matching[-1]
        return self._statuses.get(key)

    def is_ready(
        self,
        model_name: str,
        device: Optional[str] = None,
        revision: Optional[str] = None,
    ) -> bool:
        status = self.get_status(model_name, device=device, revision=revision)
        return status is not None and status.ready

    def detect_hardware(self):
        if self._torch is None and not self._torch_unavailable:
            try:
                import importlib
                self._torch = importlib.import_module("torch")
            except ImportError:
                self._torch_unavailable = True

        cpu_available = os.cpu_count() is not None
        gpu_available = False
        gpu_device = "cpu"
        torch_backend: Any = self._torch
        if not self._torch_unavailable and torch_backend is not None:
            try:
                if bool(torch_backend.cuda.is_available()):
                    gpu_available = True
                    gpu_device = "cuda"
                else:
                    backends = getattr(torch_backend, "backends", None)
                    mps = getattr(backends, "mps", None)
                    if mps is not None and bool(mps.is_available()):
                        gpu_available = True
                        gpu_device = "mps"
            except (AttributeError, RuntimeError):
                gpu_available = False
        return cpu_available, gpu_available, gpu_device

    @staticmethod
    def resolve_device(
        requested_device: str,
        cpu_available: bool,
        gpu_available: bool,
        gpu_device: str,
    ) -> str:
        if not isinstance(requested_device, str) or not requested_device.strip():
            raise ValueError("device cannot be empty")
        requested_device = requested_device.strip().lower()
        if not cpu_available:
            raise EmbeddingError("A CPU device is not available")
        if requested_device == "auto":
            return gpu_device if gpu_available else "cpu"
        if requested_device == "gpu":
            if not gpu_available:
                raise EmbeddingError(
                    "A GPU was requested, but no supported GPU is available"
                )
            return gpu_device
        if requested_device == "cpu":
            return "cpu"
        if requested_device.startswith("cuda"):
            if not gpu_available or gpu_device != "cuda":
                raise EmbeddingError(
                    "CUDA was requested, but no CUDA GPU is available"
                )
            return requested_device
        if requested_device.startswith("mps"):
            if not gpu_available or gpu_device != "mps":
                raise EmbeddingError(
                    "MPS was requested, but no Apple GPU is available"
                )
            return requested_device
        raise ValueError(
            "Unsupported embedding device {!r}; use auto, cpu, cuda, or mps".format(
                requested_device
            )
        )

    def _load_model(
        self,
        model_name: str,
        device: str,
        revision: Optional[str],
    ):
        if self._model_factory is not None:
            options = {"device": device}
            if revision is not None:
                options["revision"] = revision
            model = self._model_factory(model_name, **options)
            return model

        try:
            import importlib
            sentence_transformers = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise MissingDependencyError(
                "ModelLoader requires sentence-transformers; install it with "
                "`python -m pip install -e \".[semantic]\"`"
            ) from exc

        options: Dict[str, object] = {"device": device}
        if revision is not None:
            options["model_kwargs"] = {"revision": revision}
            options["tokenizer_kwargs"] = {"revision": revision}
        try:
            model = sentence_transformers.SentenceTransformer(model_name, **options)
        except Exception as exc:
            raise EmbeddingError(
                "Could not load pretrained embedding model {!r}: {}".format(
                    model_name, exc
                )
            ) from exc
        return model

    def _load_tokenizer(
        self,
        model_name: str,
        model,
        revision: Optional[str],
    ):
        if self._tokenizer_factory is not None:
            options = {}
            if revision is not None:
                options["revision"] = revision
            return self._tokenizer_factory(model_name, **options)

        first_module = getattr(model, "_first_module", None)
        if callable(first_module):
            first_module = first_module()
        if first_module is not None:
            tokenizer = getattr(first_module, "tokenizer", None)
            if tokenizer is not None:
                return tokenizer

        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is not None:
            return tokenizer

        try:
            import importlib
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise MissingDependencyError(
                "ModelLoader could not find an associated tokenizer and "
                "transformers is unavailable; install sentence-transformers "
                "with `python -m pip install -e \".[semantic]\"`"
            ) from exc

        options: Dict[str, object] = {"use_fast": True}
        if revision is not None:
            options["revision"] = revision
        try:
            return transformers.AutoTokenizer.from_pretrained(
                model_name, **options
            )
        except Exception as exc:
            raise EmbeddingError(
                "Could not load tokenizer for embedding model {!r}: {}".format(
                    model_name, exc
                )
            ) from exc

    def _verify_dimensions(
        self,
        model,
        expected_dimensions: Optional[int],
    ) -> int:
        encode = getattr(model, "encode", None)
        if not callable(encode):
            raise EmbeddingError(
                "Initialized embedding model does not provide encode()"
            )
        try:
            vectors = encode(
                ["embedding model initialization probe"],
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(
                "Could not verify initialized embedding model dimensions"
            ) from exc
        import numpy as np
        vectors = np.asarray(vectors, dtype=np.float32)
        if (
            vectors.ndim != 2
            or vectors.shape[0] != 1
            or vectors.shape[1] <= 0
            or not np.isfinite(vectors).all()
        ):
            raise EmbeddingError(
                "Embedding initialization probe returned invalid dimensions"
            )
        dimensions = int(vectors.shape[1])

        dimensions = int(dimensions)
        if dimensions <= 0:
            raise EmbeddingError(
                "Embedding model returned non-positive dimensions"
            )
        if expected_dimensions is not None and dimensions != expected_dimensions:
            raise EmbeddingError(
                "Embedding model returned {} dimensions; configuration requires {}".format(
                    dimensions, expected_dimensions
                )
            )
        return dimensions
