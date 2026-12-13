"""Vector store interface plus shared filter semantics.

Filters are evaluated *inside* the store (pre-filtering), never after top-k,
so ACL-restricted users still get a full top-k of documents they may see.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from rag.models import Chunk, ScoredChunk


class SearchFilter(BaseModel):
    tenant_id: str
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    doc_ids: list[str] | None = None
    # exact-match metadata constraints, e.g. {"department": "hr", "lang": "en"}
    metadata: dict[str, Any] = Field(default_factory=dict)

    def matches(self, c: Chunk) -> bool:
        if c.tenant_id != self.tenant_id:
            return False
        if "*" not in self.acl_groups and not set(c.acl_groups) & set(self.acl_groups):
            return False
        if self.doc_ids is not None and c.doc_id not in self.doc_ids:
            return False
        for k, v in self.metadata.items():
            cv = c.metadata.get(k)
            if isinstance(v, list):
                if cv not in v:
                    return False
            elif cv != v:
                return False
        return True


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def delete_doc(self, doc_id: str) -> None: ...

    @abstractmethod
    def search(self, vector: np.ndarray, k: int, flt: SearchFilter) -> list[ScoredChunk]: ...

    @abstractmethod
    def get(self, chunk_ids: list[str]) -> list[Chunk]: ...

    @abstractmethod
    def neighbors(self, doc_id: str, ordinals: list[int]) -> list[Chunk]: ...

    @abstractmethod
    def all_chunks(self) -> list[Chunk]: ...

    def allowed_ids(self, flt: SearchFilter) -> set[str] | None:
        """Optional: ids passing ``flt`` (lets BM25 pre-filter). None = unsupported."""
        return None

    def vectors_for(self, chunk_ids: list[str]) -> np.ndarray | None:
        """Optional: stored vectors for MMR. Return None if unsupported."""
        return None

    def persist(self) -> None:  # noqa: B027 - optional hook
        pass

    def refresh_if_stale(self) -> bool:
        """Reload state written by another process. Remote stores need nothing."""
        return False

    @abstractmethod
    def count(self) -> int: ...
