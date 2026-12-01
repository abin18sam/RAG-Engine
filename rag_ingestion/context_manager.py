"""Ordering and section context for document chunks."""

import re
from typing import List, Optional, Sequence, Tuple

from .models import Chunk

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")


class ContextManager:
    def add_relationships(
        self, chunks: Sequence[Chunk], positions: Sequence[Tuple[int, int]], source_text: str
    ) -> List[Chunk]:
        if len(chunks) != len(positions):
            raise ValueError("each chunk must have one source position")
        headings = self._headings(source_text)
        result = list(chunks)
        for index, chunk in enumerate(result):
            chunk.previous_chunk_id = result[index - 1].id if index else None
            chunk.next_chunk_id = result[index + 1].id if index + 1 < len(result) else None
            chunk.section_title = self._section_for(positions[index][0], headings)
        return result

    @staticmethod
    def _headings(source_text: str) -> List[Tuple[int, str]]:
        headings = []
        offset = 0
        for line in source_text.splitlines(keepends=True):
            match = _HEADING_RE.match(line.rstrip("\r\n"))
            if match:
                headings.append((offset, match.group(1).strip()))
            offset += len(line)
        return headings

    @staticmethod
    def _section_for(
        position: int, headings: Sequence[Tuple[int, str]]
    ) -> Optional[str]:
        section = None
        for offset, title in headings:
            if offset > position:
                break
            section = title
        return section
