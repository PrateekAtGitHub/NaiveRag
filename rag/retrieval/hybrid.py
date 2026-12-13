"""Hybrid retrieval: dense (multi-query + HyDE) and BM25, fused with weighted RRF."""
from __future__ import annotations

import asyncio
from collections import defaultdict

import numpy as np

from rag.config import Settings
from rag.index import Index
from rag.models import ScoredChunk
from rag.retrieval.query_transform import QueryPlan
from rag.stores.base import SearchFilter
from rag.stores.bm25 import sparse_search


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, float, list[ScoredChunk]]], k: int = 60
) -> list[ScoredChunk]:
    """ranked_lists: [(name, weight, results)]. Score = Σ weight / (k + rank)."""
    fused: dict[str, float] = defaultdict(float)
    best: dict[str, ScoredChunk] = {}
    per_stage: dict[str, dict[str, float]] = defaultdict(dict)
    for name, weight, results in ranked_lists:
        for rank, sc in enumerate(results, start=1):
            cid = sc.chunk.chunk_id
            fused[cid] += weight / (k + rank)
            best.setdefault(cid, sc)
            prev = per_stage[cid].get(name)
            per_stage[cid][name] = max(prev, sc.score) if prev is not None else sc.score
    out = [
        ScoredChunk(chunk=best[cid].chunk, score=s, scores={**per_stage[cid], "rrf": s})
        for cid, s in fused.items()
    ]
    out.sort(key=lambda x: -x.score)
    if out:  # normalise to [0, 1] so a single relevance threshold works across queries
        top = out[0].score
        for sc in out:
            sc.score = sc.score / top
    return out


class HybridRetriever:
    def __init__(self, settings: Settings, index: Index):
        self.s = settings
        self.index = index

    def _dense(self, text: str, flt: SearchFilter) -> list[ScoredChunk]:
        vec = self.index.embedder.embed_query(text)
        return self.index.vectors.search(vec, self.s.dense_top_k, flt)

    def _dense_doc_vector(self, passage: str, flt: SearchFilter) -> list[ScoredChunk]:
        # HyDE passage is a pseudo-document: embed it as a document, not a query
        vec = self.index.embedder.embed_documents([passage])[0]
        return self.index.vectors.search(vec, self.s.dense_top_k, flt)

    def _sparse(self, text: str, flt: SearchFilter) -> list[ScoredChunk]:
        return sparse_search(self.index.bm25, self.index.vectors, text, self.s.sparse_top_k, flt)

    async def retrieve(self, plan: QueryPlan, flt: SearchFilter) -> list[ScoredChunk]:
        mode = self.s.retrieval_mode
        tasks: list[tuple[str, float, object]] = []
        if mode in ("hybrid", "dense"):
            for i, q in enumerate(plan.variants):
                # the standalone query weighs more than paraphrases
                w = self.s.dense_weight * (1.0 if i == 0 else 0.6)
                tasks.append((f"dense_{i}", w, asyncio.to_thread(self._dense, q, flt)))
            if plan.hyde_passage:
                tasks.append(("hyde", self.s.dense_weight * 0.6,
                              asyncio.to_thread(self._dense_doc_vector, plan.hyde_passage, flt)))
        if mode in ("hybrid", "sparse"):
            tasks.append(("sparse", self.s.sparse_weight, asyncio.to_thread(self._sparse, plan.keyword_query, flt)))

        results = await asyncio.gather(*(t[2] for t in tasks))
        lists = [(name, w, res) for (name, w, _), res in zip(tasks, results)]

        # Absolute relevance gate. RRF scores are rank-based, so they cannot tell
        # "best of a bad bunch" from a real match; raw retriever scores can.
        best_dense = max((r[0].score for n, _, r in lists if n.startswith("dense") and r), default=None)
        best_sparse = max((r[0].score for n, _, r in lists if n == "sparse" and r), default=None)
        dense_ok = best_dense is not None and best_dense >= self.s.abstain_min_dense
        sparse_ok = best_sparse is not None and best_sparse >= self.s.abstain_min_sparse
        if mode == "sparse":
            dense_ok = False
            sparse_ok = best_sparse is not None  # no dense signal to gate on
        if not (dense_ok or sparse_ok):
            return []
        fused = reciprocal_rank_fusion(lists, k=self.s.rrf_k)
        return [sc for sc in fused if sc.score >= self.s.min_relevance]


def mmr(candidates: list[ScoredChunk], vectors: np.ndarray | None, query_vec: np.ndarray,
        top_k: int, lam: float) -> list[ScoredChunk]:
    """Maximal Marginal Relevance: trade relevance for diversity (removes near-identical chunks)."""
    if vectors is None or lam >= 1.0 or len(candidates) <= top_k:
        return candidates[:top_k]
    rel = np.array([c.score for c in candidates], dtype=np.float32)
    rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
    sim = vectors @ vectors.T
    selected: list[int] = []
    remaining = list(range(len(candidates)))
    while remaining and len(selected) < top_k:
        if not selected:
            best = remaining[int(np.argmax(rel[remaining]))]
        else:
            red = sim[np.ix_(remaining, selected)].max(axis=1)
            scores = lam * rel[remaining] - (1 - lam) * red
            best = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining.remove(best)
    return [candidates[i] for i in selected]
