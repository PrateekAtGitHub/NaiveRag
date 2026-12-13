"""Embedding providers behind one interface, with a persistent embedding cache.

* ``sentence_transformers`` - local model (default ``BAAI/bge-small-en-v1.5``)
* ``voyage``                - hosted Voyage AI embeddings (``VOYAGE_API_KEY``)
* ``gemini``                - Google ``gemini-embedding-001`` (``GEMINI_API_KEY``)
* ``hash``                  - dependency-free feature hashing; for tests / CI only

The cache (SQLite, keyed by model + text hash) makes re-indexing after a chunking
or metadata change cheap, and is shared by every worker on the host.
"""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
import zlib
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from rag.config import Settings
from rag.models import sha256

log = logging.getLogger(__name__)


def l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class Embedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def _embed(self, texts: list[str], is_query: bool) -> np.ndarray: ...

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(self._embed(texts, is_query=False))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._embed([text], is_query=True))[0]


class HashEmbedder(Embedder):
    """Signed feature hashing over word uni/bi-grams + char trigrams. Deterministic."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"\w+", text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            w = f"#{w}#"
            feats += [w[i : i + 3] for i in range(len(w) - 2)]
        return feats

    def _embed(self, texts, is_query):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f in self._features(t):
                h = zlib.crc32(f.encode())
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return out


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model: str, batch_size: int, query_prefix: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = model
        self.batch_size = batch_size
        self.query_prefix = query_prefix

    def _embed(self, texts, is_query):
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        return np.asarray(
            self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


class VoyageEmbedder(Embedder):
    def __init__(self, model: str, batch_size: int):
        import voyageai

        self.client = voyageai.Client()
        self.name = model
        self.batch_size = min(batch_size, 128)
        self.dim = len(self.client.embed(["probe"], model=model).embeddings[0])

    def _embed(self, texts, is_query):
        vecs = []
        for i in range(0, len(texts), self.batch_size):
            r = self.client.embed(
                texts[i : i + self.batch_size], model=self.name, input_type="query" if is_query else "document"
            )
            vecs.extend(r.embeddings)
        return np.asarray(vecs, dtype=np.float32)


class GeminiEmbedder(Embedder):
    """Gemini embeddings with retrieval task types. Vectors are re-normalised because
    reduced ``output_dimensionality`` vectors are not unit length."""

    def __init__(self, api_key: str, model: str, dim: int, batch_size: int):
        from google import genai
        from google.genai import types

        self.types = types
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(
                attempts=6, http_status_codes=[429, 500, 502, 503, 504])),
        )
        self.name = f"{model}-{dim}"
        self.model = model
        self.dim = dim
        self.batch_size = min(batch_size, 100)  # API limit per request

    def _embed(self, texts, is_query):
        task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        vecs = []
        for i in range(0, len(texts), self.batch_size):
            r = self.client.models.embed_content(
                model=self.model,
                contents=texts[i : i + self.batch_size],
                config=self.types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
            )
            vecs.extend(e.values for e in r.embeddings)
        return np.asarray(vecs, dtype=np.float32)


class CachedEmbedder(Embedder):
    """Wraps any embedder with a persistent per-text cache for documents."""

    def __init__(self, inner: Embedder, path: Path):
        self.inner = inner
        self.name, self.dim = inner.name, inner.dim
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")

    def _embed(self, texts, is_query):  # pragma: no cover - not used directly
        return self.inner._embed(texts, is_query)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        keys = [sha256(f"{self.name}\x00{t}") for t in texts]
        out: list[np.ndarray | None] = [None] * len(texts)
        with self._lock:
            for i in range(0, len(keys), 500):
                batch = keys[i : i + 500]
                rows = self._db.execute(
                    f"SELECT k, v FROM emb WHERE k IN ({','.join('?' * len(batch))})", batch
                ).fetchall()
                found = {k: np.frombuffer(v, dtype=np.float32) for k, v in rows}
                for j, k in enumerate(batch):
                    if k in found:
                        out[i + j] = found[k]
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            fresh = self.inner.embed_documents([texts[i] for i in missing])
            with self._lock:
                self._db.executemany(
                    "INSERT OR REPLACE INTO emb VALUES (?, ?)",
                    [(keys[i], fresh[n].tobytes()) for n, i in enumerate(missing)],
                )
                self._db.commit()
            for n, i in enumerate(missing):
                out[i] = fresh[n]
        log.debug("embedding cache: %d hits, %d misses", len(texts) - len(missing), len(missing))
        return np.vstack(out).astype(np.float32) if out else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.inner.embed_query(text)


def build_embedder(s: Settings) -> Embedder:
    if s.embedding_provider == "hash":
        inner: Embedder = HashEmbedder(s.embedding_dim)
    elif s.embedding_provider == "gemini":
        if not s.gemini_api_key:
            raise RuntimeError("RAG_EMBEDDING_PROVIDER=gemini needs GEMINI_API_KEY in .env")
        inner = GeminiEmbedder(s.gemini_api_key.get_secret_value(), s.gemini_embedding_model,
                               s.embedding_dim, s.embedding_batch_size)
    elif s.embedding_provider == "voyage":
        inner = VoyageEmbedder(s.embedding_model, s.embedding_batch_size)
    else:
        try:
            inner = SentenceTransformerEmbedder(s.embedding_model, s.embedding_batch_size, s.embedding_query_prefix)
        except ImportError:
            log.warning(
                "sentence-transformers is not installed; falling back to the hash embedder. "
                "Install with `pip install -e .[local-models]` for production-quality retrieval."
            )
            inner = HashEmbedder(s.embedding_dim)
    return CachedEmbedder(inner, s.data_dir / "embedding_cache.sqlite3")
