"""Core domain models shared by the indexing and query pipelines."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def sha256(text: str | bytes) -> str:
    if isinstance(text, str):
        text = text.encode("utf-8")
    return hashlib.sha256(text).hexdigest()


class Section(BaseModel):
    """A logical piece of a raw document (page, heading section, table...)."""

    text: str
    page: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    kind: str = "text"  # text | table | code


class Document(BaseModel):
    """A source document after loading, before chunking."""

    doc_id: str
    source: str                         # path / URL / connector URI
    title: str
    mime_type: str
    sections: list[Section]
    content_hash: str
    tenant_id: str = "default"
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)


class Chunk(BaseModel):
    """The unit of retrieval."""

    chunk_id: str
    doc_id: str
    text: str                           # text that is shown to the LLM
    embed_text: str | None = None       # text that is embedded (may include context header)
    ordinal: int                        # position inside the document
    token_count: int
    tenant_id: str = "default"
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def indexed_text(self) -> str:
        return self.embed_text or self.text


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    scores: dict[str, float] = Field(default_factory=dict)  # per-stage scores for debugging


class Principal(BaseModel):
    """Authenticated caller. Drives tenant isolation and document-level ACLs."""

    key_id: str
    tenant_id: str = "default"
    groups: list[str] = Field(default_factory=lambda: ["public"])
    role: str = "reader"  # reader | writer | admin

    def can_write(self) -> bool:
        return self.role in ("writer", "admin")


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    title: str
    source: str
    page: int | None = None
    cited_text: str | None = None


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    request_id: str
    rewritten_queries: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    usage: dict[str, int] = Field(default_factory=dict)
    cached: bool = False
