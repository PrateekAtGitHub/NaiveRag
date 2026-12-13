"""Okapi BM25 sparse index with incremental add/delete and persistence.

Lexical retrieval catches what embeddings miss: product codes, error strings,
acronyms, names, exact phrases. Fused with dense results via RRF.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from collections import Counter, defaultdict
from pathlib import Path

from rag.models import Chunk, ScoredChunk
from rag.stores.base import SearchFilter

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i if in into is it its me my no not of on or our "
    "she so that the their them then there these they this to was we were what when where which who why will with "
    "you your do does did can could should would how".split()
)


def tokenize(text: str) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    out = []
    for t in toks:
        if t in STOPWORDS:
            continue
        out.append(t)
        if any(ch in t for ch in "-_."):  # also index parts of compound tokens
            out.extend(p for p in re.split(r"[-_.]", t) if p and p not in STOPWORDS)
    return out


class BM25Index:
    def __init__(self, path: Path, k1: float = 1.5, b: float = 0.75):
        self.path = path
        self.k1, self.b = k1, b
        self._lock = threading.RLock()
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)  # term -> {chunk_id: tf}
        self.doc_len: dict[str, int] = {}
        self.chunk_doc: dict[str, str] = {}
        self._load()

    def refresh_if_stale(self) -> bool:
        mtime = self.path.stat().st_mtime if self.path.exists() else 0.0
        if mtime > self._loaded_mtime:
            with self._lock:
                self._load()
            return True
        return False

    def _load(self) -> None:
        self._loaded_mtime = self.path.stat().st_mtime if self.path.exists() else 0.0
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text())
        self.postings = defaultdict(dict, data["postings"])
        self.doc_len = data["doc_len"]
        self.chunk_doc = data["chunk_doc"]

    def persist(self) -> None:
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"postings": self.postings, "doc_len": self.doc_len, "chunk_doc": self.chunk_doc}))
            os.replace(tmp, self.path)
            self._loaded_mtime = self.path.stat().st_mtime

    def add(self, chunks: list[Chunk]) -> None:
        with self._lock:
            for c in chunks:
                if c.chunk_id in self.doc_len:
                    self._remove_chunk(c.chunk_id)
                tf = Counter(tokenize(c.indexed_text))
                for term, n in tf.items():
                    self.postings[term][c.chunk_id] = n
                self.doc_len[c.chunk_id] = sum(tf.values())
                self.chunk_doc[c.chunk_id] = c.doc_id

    def _remove_chunk(self, chunk_id: str) -> None:
        for term in list(self.postings):
            p = self.postings[term]
            if chunk_id in p:
                del p[chunk_id]
                if not p:
                    del self.postings[term]
        self.doc_len.pop(chunk_id, None)
        self.chunk_doc.pop(chunk_id, None)

    def delete_doc(self, doc_id: str) -> None:
        with self._lock:
            ids = {cid for cid, d in self.chunk_doc.items() if d == doc_id}
            if not ids:
                return
            for term in list(self.postings):
                p = self.postings[term]
                for cid in ids & p.keys():
                    del p[cid]
                if not p:
                    del self.postings[term]
            for cid in ids:
                self.doc_len.pop(cid, None)
                self.chunk_doc.pop(cid, None)

    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        """Returns (chunk_id, score). ``allowed`` pre-filters by chunk id (ACL / tenant)."""
        with self._lock:
            n = len(self.doc_len)
            if n == 0:
                return []
            avgdl = sum(self.doc_len.values()) / n
            scores: dict[str, float] = defaultdict(float)
            for term in set(tokenize(query)):
                p = self.postings.get(term)
                if not p:
                    continue
                idf = math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                for cid, tf in p.items():
                    if allowed is not None and cid not in allowed:
                        continue
                    dl = self.doc_len[cid]
                    scores[cid] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / avgdl))
            return sorted(scores.items(), key=lambda x: -x[1])[:k]


def sparse_search(index: BM25Index, store, query: str, k: int, flt: SearchFilter) -> list[ScoredChunk]:
    """BM25 search, pre-filtered by the store's allowed ids when it can compute them,
    followed by an authoritative filter check against stored chunk metadata."""
    allowed = store.allowed_ids(flt)
    hits = index.search(query, k if allowed is not None else k * 5, allowed)
    chunks = {c.chunk_id: c for c in store.get([cid for cid, _ in hits])}
    out = []
    for cid, s in hits:
        c = chunks.get(cid)
        if c is not None and flt.matches(c):
            out.append(ScoredChunk(chunk=c, score=s, scores={"sparse": s}))
        if len(out) >= k:
            break
    return out
