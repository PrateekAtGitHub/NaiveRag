"""Embedded vector store: numpy matrix + JSON-lines metadata, atomic persistence.

Exact cosine search; comfortably handles ~1M chunks of 384-d vectors on one
node (≈1.5 GB RAM). Beyond that, or for multi-replica serving, use Qdrant.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

from rag.models import Chunk, ScoredChunk
from rag.stores.base import SearchFilter, VectorStore


class LocalVectorStore(VectorStore):
    def __init__(self, directory: Path, dim: int):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._lock = threading.RLock()
        self._chunks: list[Chunk] = []
        self._ids: dict[str, int] = {}
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._load()

    # ---- persistence -------------------------------------------------------
    @property
    def _vec_path(self) -> Path:
        return self.dir / "vectors.npy"

    @property
    def _meta_path(self) -> Path:
        return self.dir / "chunks.jsonl"

    def _mtime(self) -> float:
        return self._meta_path.stat().st_mtime if self._meta_path.exists() else 0.0

    def refresh_if_stale(self) -> bool:
        """Reload if another process (e.g. the offline indexer) replaced the files."""
        if self._mtime() > self._loaded_mtime:
            with self._lock:
                self._load()
            return True
        return False

    def _load(self) -> None:
        self._loaded_mtime = self._mtime()
        if not self._meta_path.exists():
            return
        with self._meta_path.open() as f:
            self._chunks = [Chunk.model_validate_json(l) for l in f if l.strip()]
        self._matrix = np.load(self._vec_path) if self._vec_path.exists() else np.zeros((0, self.dim), np.float32)
        if self._matrix.shape[0] != len(self._chunks):
            raise RuntimeError("Index corrupted: vector/metadata count mismatch. Re-run ingestion with --rebuild.")
        if self._matrix.shape[0] and self._matrix.shape[1] != self.dim:
            raise RuntimeError(
                f"Index dimension {self._matrix.shape[1]} != embedder dimension {self.dim}. "
                "Embedding model changed: re-index with --rebuild."
            )
        self._ids = {c.chunk_id: i for i, c in enumerate(self._chunks)}

    def persist(self) -> None:
        with self._lock:
            tmp_vec = self.dir / "vectors.tmp.npy"
            tmp_meta = self.dir / "chunks.tmp.jsonl"
            np.save(tmp_vec, self._matrix)
            with tmp_meta.open("w") as f:
                for c in self._chunks:
                    f.write(c.model_dump_json() + "\n")
            os.replace(tmp_vec, self._vec_path)  # atomic swap
            os.replace(tmp_meta, self._meta_path)
            self._loaded_mtime = self._mtime()

    # ---- writes ------------------------------------------------------------
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks/vectors length mismatch")
        with self._lock:
            new_rows, new_chunks = [], []
            for c, v in zip(chunks, vectors):
                if c.chunk_id in self._ids:
                    i = self._ids[c.chunk_id]
                    self._chunks[i] = c
                    self._matrix[i] = v
                else:
                    self._ids[c.chunk_id] = len(self._chunks) + len(new_chunks)
                    new_chunks.append(c)
                    new_rows.append(v)
            if new_chunks:
                self._chunks.extend(new_chunks)
                self._matrix = np.vstack([self._matrix, np.asarray(new_rows, dtype=np.float32)])

    def delete_doc(self, doc_id: str) -> None:
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
            if len(keep) == len(self._chunks):
                return
            self._chunks = [self._chunks[i] for i in keep]
            self._matrix = self._matrix[keep] if keep else np.zeros((0, self.dim), np.float32)
            self._ids = {c.chunk_id: i for i, c in enumerate(self._chunks)}

    # ---- reads -------------------------------------------------------------
    def search(self, vector: np.ndarray, k: int, flt: SearchFilter) -> list[ScoredChunk]:
        with self._lock:
            if not self._chunks:
                return []
            mask = np.fromiter((flt.matches(c) for c in self._chunks), dtype=bool, count=len(self._chunks))
            idx = np.nonzero(mask)[0]
            if idx.size == 0:
                return []
            sims = self._matrix[idx] @ vector.astype(np.float32)
            top = np.argsort(-sims)[:k]
            return [
                ScoredChunk(chunk=self._chunks[idx[t]], score=float(sims[t]), scores={"dense": float(sims[t])})
                for t in top
            ]

    def allowed_ids(self, flt: SearchFilter) -> set[str]:
        with self._lock:
            return {c.chunk_id for c in self._chunks if flt.matches(c)}

    def get(self, chunk_ids: list[str]) -> list[Chunk]:
        with self._lock:
            return [self._chunks[self._ids[c]] for c in chunk_ids if c in self._ids]

    def vectors_for(self, chunk_ids: list[str]) -> np.ndarray | None:
        with self._lock:
            rows = [self._ids[c] for c in chunk_ids if c in self._ids]
            return self._matrix[rows] if len(rows) == len(chunk_ids) else None

    def neighbors(self, doc_id: str, ordinals: list[int]) -> list[Chunk]:
        want = set(ordinals)
        with self._lock:
            return [c for c in self._chunks if c.doc_id == doc_id and c.ordinal in want]

    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks)

    def count(self) -> int:
        return len(self._chunks)
