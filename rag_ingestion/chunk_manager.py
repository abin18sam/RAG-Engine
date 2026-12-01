"""Build, validate, and serialize structured document chunks."""

import json
import logging
from typing import List, Optional, Sequence, Set

from .chunk_identifier import create_chunk_id
from .chunk_validator import ChunkValidator
from .cleaning import clean_text
from .context_manager import ContextManager
from .metadata_manager import build_chunk_metadata, locate_chunk
from .models import Chunk, Document

LOGGER = logging.getLogger(__name__)


class ChunkManager:
    def __init__(
        self,
        max_size: int,
        validator: Optional[ChunkValidator] = None,
        context_manager: Optional[ContextManager] = None,
    ):
        if max_size <= 0:
            raise ValueError("max_size must be greater than zero")
        self.max_size = max_size
        self.validator = validator or ChunkValidator()
        self.context_manager = context_manager or ContextManager()

    def create_chunks(
        self,
        document: Document,
        pieces: Sequence[str],
        seen_content: Optional[Set[str]] = None,
    ) -> List[Chunk]:
        source_text = clean_text(document.text)
        known_content = seen_content if seen_content is not None else set()
        chunks = []
        positions = []
        search_from = 0

        for position, piece in enumerate(pieces):
            if not isinstance(piece, str):
                raise TypeError("split pieces must be strings")
            cleaned_piece = clean_text(piece)
            start, end = locate_chunk(source_text, cleaned_piece, search_from)
            search_from = start + 1
            metadata = build_chunk_metadata(document, position, start, end)
            chunk = Chunk(
                id=create_chunk_id(document.source, position, cleaned_piece),
                text=cleaned_piece,
                metadata=metadata,
                position=position,
            )
            chunk = self.validator.validate(chunk, self.max_size)
            if self.validator.is_duplicate(chunk, known_content):
                LOGGER.info(
                    "Skipping duplicate chunk at position %d from %s",
                    position,
                    document.source,
                )
                continue
            chunks.append(chunk)
            positions.append((start, end))

        return self.context_manager.add_relationships(chunks, positions, source_text)

    @staticmethod
    def to_json(chunks: Sequence[Chunk], indent: int = 2) -> str:
        """Serialize structured chunks as a JSON array."""
        return json.dumps(
            [
                {
                    "id": chunk.id,
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "position": chunk.position,
                    "previous_chunk_id": chunk.previous_chunk_id,
                    "next_chunk_id": chunk.next_chunk_id,
                    "section_title": chunk.section_title,
                }
                for chunk in chunks
            ],
            ensure_ascii=False,
            indent=indent,
        )
