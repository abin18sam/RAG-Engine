"""Validate embedding vectors and their associations with model inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING

import numpy as np

from .models import EmbeddingError

if TYPE_CHECKING:
    from .embedding_generator import GeneratedEmbeddingBatch


@dataclass(frozen=True)
class EmbeddingValidationReport:
    dimension_valid: bool
    null_valid: bool
    nan_valid: bool
    infinity_valid: bool
    data_type_valid: bool
    zero_vector_valid: bool
    model_valid: bool
    batch_valid: bool
    mapping_valid: bool
    status: str
    errors: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dimension_valid": self.dimension_valid,
            "null_valid": self.null_valid,
            "nan_valid": self.nan_valid,
            "infinity_valid": self.infinity_valid,
            "data_type_valid": self.data_type_valid,
            "zero_vector_valid": self.zero_vector_valid,
            "model_valid": self.model_valid,
            "batch_valid": self.batch_valid,
            "mapping_valid": self.mapping_valid,
            "status": self.status,
            "errors": list(self.errors),
        }

    def raise_for_invalid(self) -> None:
        if self.status != "validated":
            raise EmbeddingValidationError(self)


class EmbeddingValidationError(EmbeddingError):
    """Raised when an embedding batch fails validation."""

    def __init__(self, report: EmbeddingValidationReport):
        self.report = report
        super().__init__(
            "Embedding batch validation failed: {}".format("; ".join(report.errors))
        )


class EmbeddingValidator:
    """Check vectors, model identity, batch completeness, and input mapping."""

    def __init__(
        self,
        expected_dimensions: Optional[int] = None,
        expected_model_name: Optional[str] = None,
        expected_model_revision: Optional[str] = None,
    ):
        if expected_dimensions is not None and (
            not isinstance(expected_dimensions, int)
            or isinstance(expected_dimensions, bool)
            or expected_dimensions <= 0
        ):
            raise ValueError("expected_dimensions must be greater than zero")
        if expected_model_name is not None and (
            not isinstance(expected_model_name, str)
            or not expected_model_name.strip()
        ):
            raise ValueError("expected_model_name cannot be empty")
        if expected_model_revision is not None and (
            not isinstance(expected_model_revision, str)
            or not expected_model_revision.strip()
        ):
            raise ValueError("expected_model_revision cannot be empty")
        self.expected_dimensions = expected_dimensions
        self.expected_model_name = expected_model_name
        self.expected_model_revision = expected_model_revision

    def validate(
        self,
        batch: GeneratedEmbeddingBatch,
        expected_ids: Optional[Sequence[str]] = None,
        expected_document_ids: Optional[Sequence[Optional[str]]] = None,
    ) -> EmbeddingValidationReport:
        vectors = getattr(batch, "vectors", None)
        try:
            array = np.asarray(vectors) if vectors is not None else None
        except (TypeError, ValueError):
            array = None

        null_valid = (
            array is not None
            and array.size > 0
            and not self._contains_null(array)
        )
        data_type_valid = (
            array is not None
            and np.issubdtype(array.dtype, np.number)
            and not np.issubdtype(array.dtype, np.complexfloating)
        )
        dimension_valid = (
            array is not None
            and array.ndim == 2
            and array.shape[0] > 0
            and array.shape[1] > 0
            and (
                self.expected_dimensions is None
                or array.shape[1] == self.expected_dimensions
            )
        )
        nan_valid = False
        infinity_valid = False
        if array is not None and data_type_valid:
            nan_valid = not bool(np.isnan(array).any())
            infinity_valid = not bool(np.isinf(array).any())
        zero_vector_valid = self._has_no_zero_vectors(array, data_type_valid)

        ids = getattr(batch, "ids", None)
        document_ids = getattr(batch, "document_ids", None)
        metadata = getattr(batch, "metadata", None)
        rows = array.shape[0] if array is not None and array.ndim == 2 else -1
        batch_valid = False
        if (
            isinstance(ids, (list, tuple))
            and isinstance(document_ids, (list, tuple))
            and isinstance(metadata, (list, tuple))
        ):
            valid_ids = all(
                isinstance(item_id, str) and bool(item_id.strip())
                for item_id in ids
            )
            batch_valid = (
                bool(dimension_valid)
                and valid_ids
                and len(ids) == rows
                and len(document_ids) == rows
                and len(metadata) == rows
                and len(set(ids)) == len(ids)
                and (
                    expected_ids is None
                    or list(ids) == list(expected_ids)
                )
            )
            if expected_document_ids is not None:
                batch_valid = (
                    batch_valid
                    and list(document_ids) == list(expected_document_ids)
                )

        model_name = getattr(batch, "model_name", None)
        model_revision = getattr(batch, "model_revision", None)
        model_valid = (
            (model_name is None or (
                isinstance(model_name, str) and bool(model_name.strip())
            ))
            and (
                self.expected_model_name is None
                or model_name == self.expected_model_name
            )
            and (
                model_revision is None
                or (
                    isinstance(model_revision, str)
                    and bool(model_revision.strip())
                )
            )
            and (
                self.expected_model_revision is None
                or model_revision == self.expected_model_revision
            )
        )

        mapping_valid = self._mapping_is_valid(
            getattr(batch, "input_type", None),
            ids,
            document_ids,
            metadata,
            rows,
        )
        checks = {
            "dimension_valid": bool(dimension_valid),
            "null_valid": bool(null_valid),
            "nan_valid": bool(nan_valid),
            "infinity_valid": bool(infinity_valid),
            "data_type_valid": bool(data_type_valid),
            "zero_vector_valid": bool(zero_vector_valid),
            "model_valid": bool(model_valid),
            "batch_valid": bool(batch_valid),
            "mapping_valid": bool(mapping_valid),
        }
        errors = [
            "{} failed".format(name.replace("_", " "))
            for name, valid in checks.items()
            if not valid
        ]
        return EmbeddingValidationReport(
            **checks,
            status="validated" if not errors else "invalid",
            errors=errors,
        )

    @staticmethod
    def _contains_null(array: np.ndarray) -> bool:
        if array.dtype != object:
            return False
        return any(value is None for value in array.flat)

    @staticmethod
    def _has_no_zero_vectors(
        array: Optional[np.ndarray],
        data_type_valid: bool,
    ) -> bool:
        if (
            array is None
            or not data_type_valid
            or array.ndim != 2
            or array.shape[0] == 0
            or array.shape[1] == 0
            or not np.isfinite(array).all()
        ):
            return False
        norms = np.linalg.norm(array.astype(np.float64), axis=1)
        return bool(np.all(norms > 0))

    @staticmethod
    def _mapping_is_valid(
        input_type: Optional[str],
        ids: Any,
        document_ids: Any,
        metadata: Any,
        rows: int,
    ) -> bool:
        if (
            input_type not in ("document", "query")
            or not isinstance(ids, (list, tuple))
            or not isinstance(document_ids, (list, tuple))
            or not isinstance(metadata, (list, tuple))
            or rows <= 0
            or len(ids) != rows
            or len(document_ids) != rows
            or len(metadata) != rows
            or not all(isinstance(item_id, str) for item_id in ids)
            or len(set(ids)) != len(ids)
        ):
            return False

        for item_id, document_id, item_metadata in zip(
            ids, document_ids, metadata
        ):
            if not isinstance(item_metadata, dict):
                return False
            if input_type == "document":
                if (
                    item_metadata.get("chunk_id") != item_id
                    or not isinstance(document_id, str)
                    or not document_id.strip()
                    or item_metadata.get("document_id") != document_id
                ):
                    return False
            elif (
                item_metadata.get("query_id") != item_id
                or document_id is not None
            ):
                return False
        return True
