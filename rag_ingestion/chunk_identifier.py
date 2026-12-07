"""Stable UUID generation for document chunks."""

import uuid

from .cleaning import normalized_content

_CHUNK_NAMESPACE = uuid.UUID("cc52ac16-76cf-5e69-90ee-d20f9f8770a3")
_DOCUMENT_NAMESPACE = uuid.UUID("81af0dcc-4539-50f2-8f02-df9a0a9efb2e")


def create_document_id(source: str) -> str:
    """Create a stable UUID for a document source."""
    return str(uuid.uuid5(_DOCUMENT_NAMESPACE, source))


def create_chunk_id(source: str, position: int, text: str) -> str:
    """Create a stable UUID for a chunk at a position in its source document."""
    identity = "{}\0{}\0{}".format(source, position, normalized_content(text))
    return str(uuid.uuid5(_CHUNK_NAMESPACE, identity))
