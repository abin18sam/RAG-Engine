"""Core input management for the embedding engine."""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .cleaning import clean_text
from .models import Chunk


class ChunkInputSchema(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    position: Optional[int] = Field(default=None, ge=0)
    previous_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    section_title: Optional[str] = None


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

    def prepare_documents(
        self,
        chunks: Sequence[Union[Chunk, Mapping[str, Any], str]],
    ) -> EmbeddingBatch:
        if isinstance(chunks, (str, bytes, Chunk, Mapping)):
            raise TypeError("document input must be a sequence of document chunks")
        if not chunks:
            raise ValueError("document input cannot be empty")

        items: List[EmbeddingText] = []
        seen_ids = set()
        seen_content = set()

        for position, chunk in enumerate(chunks):
            if isinstance(chunk, Chunk):
                payload = {
                    "id": chunk.id,
                    "text": chunk.text,
                    "metadata": dict(chunk.metadata),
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

            try:
                validated = ChunkInputSchema.model_validate(payload)
            except ValidationError as exc:
                raise ValueError("invalid document chunk at index {}: {}".format(position, exc)) from exc

            text = clean_text(validated.text)
            if not text:
                raise ValueError("document chunk text cannot be empty")

            normalized = " ".join(text.casefold().split())
            if validated.id in seen_ids:
                raise ValueError("duplicate document chunk id: {}".format(validated.id))
            if normalized in seen_content:
                raise ValueError("duplicate document chunk content at index {}".format(position))

            seen_ids.add(validated.id)
            seen_content.add(normalized)
            metadata = dict(validated.metadata)
            metadata.update(
                {
                    "chunk_id": validated.id,
                    "position": (
                        validated.position
                        if validated.position is not None
                        else position
                    ),
                    "previous_chunk_id": validated.previous_chunk_id,
                    "next_chunk_id": validated.next_chunk_id,
                    "section_title": validated.section_title,
                }
            )
            items.append(EmbeddingText(text=text, metadata=metadata))

        return EmbeddingBatch(input_type="document", items=items)

    def prepare_query(self, query: str) -> EmbeddingBatch:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        text = clean_text(query)
        if not text:
            raise ValueError("query cannot be empty")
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
