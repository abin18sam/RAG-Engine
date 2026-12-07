"""Core input management for the embedding engine."""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from .input_validator import InputValidator
from .models import Chunk


@dataclass
class EmbeddingText:
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbeddingBatch:
    input_type: str
    items: List[EmbeddingText]


class InputManager:
    """Validate and normalize documents and queries before embedding."""

    def __init__(self, validator: Optional[InputValidator] = None):
        self.validator = validator or InputValidator()

    def prepare_documents(
        self,
        chunks: Sequence[Union[Chunk, Mapping[str, Any], str]],
    ) -> EmbeddingBatch:
        if isinstance(chunks, (str, bytes, Chunk, Mapping)):
            raise TypeError("document input must be a sequence of document chunks")
        payloads = []
        for chunk in chunks:
            if isinstance(chunk, Chunk):
                payload = {
                    "id": chunk.id,
                    "text": chunk.text,
                    "metadata": dict(chunk.metadata),
                    "document_id": chunk.metadata.get("document_id"),
                    "position": chunk.position,
                    "previous_chunk_id": chunk.previous_chunk_id,
                    "next_chunk_id": chunk.next_chunk_id,
                    "section_title": chunk.section_title,
                }
            elif isinstance(chunk, Mapping):
                payload = dict(chunk)
            elif isinstance(chunk, str):
                try:
                    payload = json.loads(chunk)
                except json.JSONDecodeError as exc:
                    raise ValueError("document chunk JSON is invalid") from exc
                if not isinstance(payload, dict):
                    raise ValueError("document chunk JSON must contain an object")
            else:
                raise TypeError(
                    "document chunks must be Chunk objects, mappings, or JSON objects"
                )

            payloads.append(payload)

        validated_chunks = self.validator.validate_documents(payloads)
        items: List[EmbeddingText] = []
        for validated in validated_chunks:
            metadata = dict(validated.metadata)
            metadata.update(
                {
                    "chunk_id": validated.id,
                    "position": validated.position,
                    "previous_chunk_id": validated.previous_chunk_id,
                    "next_chunk_id": validated.next_chunk_id,
                    "section_title": validated.section_title,
                }
            )
            items.append(EmbeddingText(text=validated.text, metadata=metadata))

        return EmbeddingBatch(input_type="document", items=items)

    def prepare_query(self, query: str) -> EmbeddingBatch:
        text = self.validator.validate_query(query)
        return EmbeddingBatch(
            input_type="query",
            items=[EmbeddingText(text=text, metadata={"input_type": "query"})],
        )

    def prepare(
        self,
        input_type: str,
        value: Union[
            str,
            Sequence[Union[Chunk, Mapping[str, Any], str]],
        ],
    ) -> EmbeddingBatch:
        if input_type == "document":
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
                raise TypeError("document input must be a sequence of chunks")
            return self.prepare_documents(value)
        if input_type == "query":
            if not isinstance(value, str):
                raise TypeError("query input must be a string")
            return self.prepare_query(value)
        raise ValueError("input_type must be 'document' or 'query'")
