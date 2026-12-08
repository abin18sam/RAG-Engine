"""Standardize and validate dense embedding vectors."""

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike

from .models import EmbeddingError


class VectorProcessor:
    """Convert vectors to a validated float32 matrix for downstream use."""

    def __init__(
        self,
        expected_dimensions: Optional[int] = None,
        normalize_embeddings: bool = True,
    ):
        if expected_dimensions is not None and (
            not isinstance(expected_dimensions, int)
            or isinstance(expected_dimensions, bool)
            or expected_dimensions <= 0
        ):
            raise ValueError("expected_dimensions must be greater than zero")
        if not isinstance(normalize_embeddings, bool):
            raise ValueError("normalize_embeddings must be a boolean")
        self.expected_dimensions = expected_dimensions
        self.normalize_embeddings = normalize_embeddings

    def process(
        self,
        vectors: ArrayLike,
        expected_rows: Optional[int] = None,
        expected_dimensions: Optional[int] = None,
    ) -> np.ndarray:
        """Return finite, non-zero vectors as a contiguous float32 matrix."""
        if expected_rows is not None and (
            not isinstance(expected_rows, int)
            or isinstance(expected_rows, bool)
            or expected_rows <= 0
        ):
            raise ValueError("expected_rows must be greater than zero")
        dimensions = (
            expected_dimensions
            if expected_dimensions is not None
            else self.expected_dimensions
        )
        if dimensions is not None and (
            not isinstance(dimensions, int)
            or isinstance(dimensions, bool)
            or dimensions <= 0
        ):
            raise ValueError("expected_dimensions must be greater than zero")

        try:
            array = np.asarray(vectors)
        except (TypeError, ValueError) as exc:
            raise EmbeddingError("Vectors must form a rectangular numeric array") from exc

        if (
            not np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.complexfloating)
        ):
            raise EmbeddingError("Vectors must contain real numeric values")
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise EmbeddingError(
                "Vectors must be a non-empty 1D vector or 2D vector matrix"
            )
        if expected_rows is not None and array.shape[0] != expected_rows:
            raise EmbeddingError(
                "Received {} vector rows; expected {}".format(
                    array.shape[0], expected_rows
                )
            )
        if dimensions is not None and array.shape[1] != dimensions:
            raise EmbeddingError(
                "Received {} vector dimensions; expected {}".format(
                    array.shape[1], dimensions
                )
            )
        if not np.isfinite(array).all():
            raise EmbeddingError("Vectors must contain only finite numbers")

        try:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                standardized = np.asarray(array, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise EmbeddingError("Vectors could not be converted to float32") from exc
        if not np.isfinite(standardized).all():
            raise EmbeddingError("Vectors are not finite after float32 conversion")

        norms = np.linalg.norm(standardized.astype(np.float64), axis=1)
        zero_rows = np.flatnonzero(norms == 0)
        if zero_rows.size:
            raise EmbeddingError(
                "Zero-length vector detected at row(s): {}".format(
                    ", ".join(str(index) for index in zero_rows)
                )
            )

        if self.normalize_embeddings:
            standardized = (
                standardized.astype(np.float64) / norms[:, np.newaxis]
            ).astype(np.float32)
            normalized_norms = np.linalg.norm(
                standardized.astype(np.float64), axis=1
            )
            if not np.allclose(
                normalized_norms, 1.0, rtol=1e-5, atol=1e-6
            ):
                raise EmbeddingError("Vector normalization failed integrity checks")

        return np.ascontiguousarray(standardized, dtype=np.float32)
