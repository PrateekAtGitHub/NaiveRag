"""Index facade: keeps the vector store, BM25 index and registry consistent."""
from __future__ import annotations

import logging
import threading

from rag.config import Settings
from rag.embeddings import Embedder, build_embedder
from rag.ingestion.registry import Registry
from rag.models import Chunk
from rag.stores.base import VectorStore
from rag.stores.bm25 import BM25Index

log = logging.getLogger(__name__)


def build_vector_store(s: Settings, dim: int) -> VectorStore:
    if s.vector_store == "qdrant":
        from rag.stores.qdrant import QdrantVectorStore

        return QdrantVectorStore(s.qdrant_url, s.qdrant_api_key, s.collection, dim)
    from rag.stores.local import LocalVectorStore

    return LocalVectorStore(s.index_dir / s.collection, dim)


class Index:
    def __init__(self, settings: Settings, embedder: Embedder | None = None):
        self.s = settings
        self.embedder = embedder or build_embedder(settings)
        self.vectors = build_vector_store(settings, self.embedder.dim)
        self.bm25 = BM25Index(settings.index_dir / f"{settings.collection}.bm25.json")
        self.registry = Registry(settings.db_path)
        self.write_lock = threading.Lock()  # single writer; readers are lock-free-ish

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed_documents([c.indexed_text for c in chunks])
        self.vectors.upsert(chunks, vecs)
        self.bm25.add(chunks)

    def delete_doc(self, doc_id: str) -> None:
        self.vectors.delete_doc(doc_id)
        self.bm25.delete_doc(doc_id)
        self.registry.delete_document(doc_id)

    def persist(self) -> None:
        self.vectors.persist()
        self.bm25.persist()

    def refresh_if_stale(self) -> None:
        if self.vectors.refresh_if_stale() | self.bm25.refresh_if_stale():
            log.info("index reloaded from disk")

    @property
    def version(self) -> str:
        return self.registry.version()

    def health(self) -> dict:
        return {
            "chunks": self.vectors.count(),
            "embedder": self.embedder.name,
            "dim": self.embedder.dim,
            **self.registry.stats(),
        }
