"""Second-stage rerankers.

* ``cross_encoder`` - local cross-encoder (bge-reranker); best quality/latency.
* ``llm``           - Gemini scores passages with structured output; no extra
                      infra, higher latency and cost. Good for low-QPS, high-stakes use.
* ``none``          - rely on RRF + MMR.
"""
from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod

from pydantic import BaseModel

from rag.config import Settings
from rag.generation.prompts import RERANK_SYSTEM
from rag.models import ScoredChunk
from rag.observability import log_event

log = logging.getLogger(__name__)


class Reranker(ABC):
    @abstractmethod
    async def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]: ...


class NoopReranker(Reranker):
    async def rerank(self, query, candidates, top_n):
        return candidates[:top_n]


class CrossEncoderReranker(Reranker):
    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def _score(self, query: str, cands: list[ScoredChunk]) -> list[float]:
        return [float(x) for x in self.model.predict([(query, c.chunk.text) for c in cands])]

    async def rerank(self, query, candidates, top_n):
        if not candidates:
            return []
        scores = await asyncio.to_thread(self._score, query, candidates)
        out = []
        for c, s in zip(candidates, scores):
            out.append(ScoredChunk(chunk=c.chunk, score=s, scores={**c.scores, "rerank": s}))
        out.sort(key=lambda x: -x.score)
        return out[:top_n]


class _Score(BaseModel):
    passage: int
    score: int


class _Scores(BaseModel):
    scores: list[_Score]


class LLMReranker(Reranker):
    def __init__(self, llm):
        self.llm = llm

    async def rerank(self, query, candidates, top_n):
        if not candidates:
            return []
        passages = "\n\n".join(
            f"<passage id=\"{i}\">\n{c.chunk.text[:2000]}\n</passage>" for i, c in enumerate(candidates)
        )
        try:
            res = await self.llm.aparse(
                system=RERANK_SYSTEM,
                prompt=f"<query>{query}</query>\n\n{passages}\n\nScore every passage.",
                schema=_Scores,
                max_tokens=4000,
            )
        except Exception as e:
            log_event(log, "LLM rerank failed; keeping fused order", level=logging.WARNING, error=str(e))
            return candidates[:top_n]
        by_id = {s.passage: s.score for s in res.scores}
        out = []
        for i, c in enumerate(candidates):
            s = float(by_id.get(i, 0)) / 10.0
            # tie-break with the fused score so ordering is stable
            out.append(ScoredChunk(chunk=c.chunk, score=s + c.score * 1e-3, scores={**c.scores, "rerank": s}))
        out.sort(key=lambda x: -x.score)
        return out[:top_n]


def build_reranker(s: Settings, llm) -> Reranker:
    if s.reranker == "cross_encoder":
        try:
            return CrossEncoderReranker(s.reranker_model)
        except ImportError:
            log.warning("sentence-transformers missing; reranker disabled")
            return NoopReranker()
    if s.reranker == "llm" and llm is not None:
        return LLMReranker(llm)
    return NoopReranker()
