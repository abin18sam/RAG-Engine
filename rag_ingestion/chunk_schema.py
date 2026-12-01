"""Pydantic schema for validating structured document chunks."""

from typing import Any, Dict, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChunkSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    metadata: Dict[str, Any]
    position: int = Field(default=0, ge=0)
    previous_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    section_title: Optional[str] = None

    @field_validator("id")
    @classmethod
    def require_uuid(cls, value: str) -> str:
        UUID(value)
        return value
