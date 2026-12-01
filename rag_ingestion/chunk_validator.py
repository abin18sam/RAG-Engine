"""Validation and duplicate detection for embedding-ready chunks."""

import json
import unicodedata
from typing import Set

from .chunk_schema import ChunkSchema
from .cleaning import normalized_content
from .models import Chunk


class ChunkValidator:
    def validate(self, chunk: Chunk, max_size: int) -> Chunk:
        if max_size <= 0:
            raise ValueError("max_size must be greater than zero")
        schema = ChunkSchema.model_validate(
            {
                "id": chunk.id,
                "text": chunk.text,
                "metadata": chunk.metadata,
                "position": chunk.position,
                "previous_chunk_id": chunk.previous_chunk_id,
                "next_chunk_id": chunk.next_chunk_id,
                "section_title": chunk.section_title,
            }
        )
        if not schema.text.strip():
            raise ValueError("chunk text cannot be empty or whitespace")
        if not any(character.isalnum() for character in schema.text):
            raise ValueError("chunk text must contain meaningful alphanumeric content")
        if len(schema.text) > max_size:
            raise ValueError(
                "chunk {} has {} characters; configured maximum is {}".format(
                    schema.id, len(schema.text), max_size
                )
            )
        if any(
            unicodedata.category(character) == "Cc"
            and character not in "\t\n\r"
            for character in schema.text
        ):
            raise ValueError("chunk text contains invalid control characters")
        source = schema.metadata.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("chunk metadata must contain a non-empty source")
        metadata_position = schema.metadata.get("position")
        metadata_chunk = schema.metadata.get("chunk")
        start = schema.metadata.get("character_start")
        end = schema.metadata.get("character_end")
        if (
            type(metadata_position) is not int
            or metadata_position != schema.position
            or type(metadata_chunk) is not int
            or metadata_chunk != schema.position
        ):
            raise ValueError("chunk metadata position must match the chunk position")
        if (
            type(start) is not int
            or type(end) is not int
            or start < 0
            or end <= start
        ):
            raise ValueError("chunk metadata must contain valid character offsets")
        try:
            json.dumps(schema.metadata, ensure_ascii=False)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("chunk metadata must be JSON serializable") from exc
        return Chunk(**schema.model_dump())

    @staticmethod
    def is_duplicate(chunk: Chunk, seen_content: Set[str]) -> bool:
        key = normalized_content(chunk.text)
        if key in seen_content:
            return True
        seen_content.add(key)
        return False
