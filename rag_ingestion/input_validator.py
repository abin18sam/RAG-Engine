"""Structural and semantic validation for embedding inputs."""

import json
import unicodedata
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .cleaning import clean_text


class ChunkInputSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: Dict[str, Any]
    position: int = Field(default=0, ge=0)
    previous_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    section_title: Optional[str] = None


class InputValidator:
    """Validate text encoding, chunk documents, and query input limits."""

    def __init__(self, max_query_chars: int = 8192):
        if max_query_chars <= 0:
            raise ValueError("max_query_chars must be greater than zero")
        self.max_query_chars = max_query_chars

    @staticmethod
    def validate_text(
        text: str,
        field_name: str = "text",
        max_chars: Optional[int] = None,
    ) -> str:
        if not isinstance(text, str):
            raise TypeError("{} must be a string".format(field_name))
        if max_chars is not None and len(text) > max_chars:
            raise ValueError(
                "{} exceeds the maximum length of {} characters".format(
                    field_name, max_chars
                )
            )
        try:
            text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError("{} is not valid UTF-8 text".format(field_name)) from exc
        if not text.strip():
            raise ValueError("{} cannot be empty or whitespace".format(field_name))
        if any(
            unicodedata.category(character) == "Cc"
            and character not in "\t\n\r"
            for character in text
        ):
            raise ValueError("{} contains invalid control characters".format(field_name))
        normalized = clean_text(text)
        if not normalized:
            raise ValueError("{} cannot be empty after normalization".format(field_name))
        return normalized

    def validate_query(self, query: str) -> str:
        return self.validate_text(
            query,
            field_name="query",
            max_chars=self.max_query_chars,
        )

    def validate_documents(
        self, chunks: Sequence[Mapping[str, Any]]
    ) -> List[ChunkInputSchema]:
        if isinstance(chunks, (str, bytes, Mapping)):
            raise TypeError("document input must be a sequence of document chunks")
        if not isinstance(chunks, Sequence):
            raise TypeError("document input must be a sequence of document chunks")
        if not chunks:
            raise ValueError("document input cannot be empty")

        validated_chunks = []
        seen_ids = set()
        for position, payload in enumerate(chunks):
            if not isinstance(payload, Mapping):
                raise TypeError(
                    "document chunk at index {} must be a mapping".format(position)
                )
            raw = dict(payload)
            metadata = raw.get("metadata")
            if not isinstance(metadata, Mapping):
                raise ValueError(
                    "document chunk at index {} must have mapping metadata".format(
                        position
                    )
                )
            if any(not isinstance(key, str) for key in metadata):
                raise ValueError(
                    "document chunk metadata keys must be strings"
                )
            try:
                json.dumps(dict(metadata), ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError(
                    "document chunk metadata must be valid JSON"
                ) from exc

            if "document_id" not in raw:
                raw["document_id"] = metadata.get("document_id")
            raw.setdefault("position", position)
            try:
                chunk = ChunkInputSchema.model_validate(raw)
            except ValidationError as exc:
                raise ValueError(
                    "invalid document chunk at index {}: {}".format(position, exc)
                ) from exc

            try:
                chunk_id = str(UUID(chunk.id))
            except (ValueError, AttributeError) as exc:
                raise ValueError(
                    "document chunk at index {} has an invalid chunk ID".format(
                        position
                    )
                ) from exc
            try:
                document_id = str(UUID(chunk.document_id))
            except (ValueError, AttributeError) as exc:
                raise ValueError(
                    "document chunk at index {} has an invalid document ID".format(
                        position
                    )
                ) from exc

            source = chunk.metadata.get("source")
            if not isinstance(source, str) or not source.strip():
                raise ValueError(
                    "document chunk at index {} must have a non-empty source".format(
                        position
                    )
                )
            metadata_document_id = chunk.metadata.get("document_id")
            if metadata_document_id is not None:
                try:
                    metadata_document_id = str(UUID(metadata_document_id))
                except (TypeError, ValueError, AttributeError) as exc:
                    raise ValueError(
                        "document chunk at index {} has an invalid metadata document ID".format(
                            position
                        )
                    ) from exc
                if metadata_document_id != document_id:
                    raise ValueError(
                        "document ID does not match chunk metadata at index {}".format(
                            position
                        )
                    )
            if chunk_id in seen_ids:
                raise ValueError("duplicate chunk ID in request: {}".format(chunk.id))
            seen_ids.add(chunk_id)
            for relation_name in ("previous_chunk_id", "next_chunk_id"):
                relation_id = getattr(chunk, relation_name)
                if relation_id is not None:
                    try:
                        canonical_relation_id = str(UUID(relation_id))
                    except (ValueError, AttributeError) as exc:
                        raise ValueError(
                            "document chunk at index {} has an invalid {}".format(
                                position, relation_name
                            )
                        ) from exc
                    setattr(chunk, relation_name, canonical_relation_id)

            text = self.validate_text(chunk.text, field_name="chunk text")
            normalized_metadata = dict(chunk.metadata)
            normalized_metadata["document_id"] = document_id
            validated_chunks.append(
                chunk.model_copy(
                    update={
                        "id": chunk_id,
                        "document_id": document_id,
                        "text": text,
                        "metadata": normalized_metadata,
                    }
                )
            )
        return validated_chunks
