"""Document and page metadata propagation for chunks."""

from typing import Any, Dict, List, Tuple

from .chunk_identifier import create_document_id
from .models import Document


def locate_chunk(text: str, piece: str, search_from: int) -> Tuple[int, int]:
    """Find a split piece in its normalized source text, including overlap."""
    start = text.find(piece, search_from)
    if start < 0:
        start = text.find(piece)
    if start < 0:
        raise ValueError("A split chunk could not be located in its source document")
    return start, start + len(piece)


def build_chunk_metadata(
    document: Document, position: int, start: int, end: int
) -> Dict[str, Any]:
    """Copy source metadata and add chunk order, offsets, and PDF page numbers."""
    metadata = dict(document.metadata)
    page_spans = metadata.pop("page_spans", [])
    metadata.update(
        {
            "source": document.source,
            "document_id": create_document_id(document.source),
            "chunk": position,
            "position": position,
            "character_start": start,
            "character_end": end,
        }
    )

    if page_spans:
        if not isinstance(page_spans, list):
            raise ValueError("page_spans metadata must be a list")
        pages = []
        for span in page_spans:
            if not isinstance(span, dict):
                raise ValueError("each page span must be a mapping")
            page_number = span.get("page")
            page_start = span.get("start")
            page_end = span.get("end")
            if (
                not isinstance(page_number, int)
                or not isinstance(page_start, int)
                or not isinstance(page_end, int)
                or page_start < 0
                or page_end < page_start
            ):
                raise ValueError("page spans require valid page, start, and end values")
            if start < page_end and end > page_start:
                pages.append(page_number)
        if pages:
            metadata["pages"] = pages
            if len(pages) == 1:
                metadata["page"] = pages[0]
            else:
                metadata["page_start"] = pages[0]
                metadata["page_end"] = pages[-1]

    return metadata
