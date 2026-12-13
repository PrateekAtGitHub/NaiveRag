"""Offline evaluation on a golden set.

Dataset (JSONL), one object per line::

    {"question": "...",
     "relevant": ["refund_policy.md", "Refunds"],   # substrings matched against chunk source/title/section
     "reference_answer": "...",                       # optional, for answer correctness
     "answerable": true}                              # false => system should abstain

Retrieval metrics: hit@k, recall@k, MRR, nDCG@k (doc-level relevance).
Answer metrics (``--generate``): LLM-as-judge (Gemini) faithfulness / relevance /
correctness (1-5), citation coverage, abstention accuracy. Run in CI to stop
quality regressions when you change chunking, embeddings or prompts.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from rag.generation.prompts import JUDGE_SYSTEM
from rag.models import Principal, ScoredChunk
from rag.retrieval.context import to_text_context


def _is_relevant(sc: ScoredChunk, needles: list[str]) -> str | None:
    md = sc.chunk.metadata
    hay = " ".join(str(md.get(k) or "") for k in ("source", "title", "section", "path")).lower()
    for n in needles:
        if n.lower() in hay:
            return n
    return None


def retrieval_metrics(results: list[ScoredChunk], needles: list[str], k: int) -> dict[str, float]:
    top = results[:k]
    rels = [_is_relevant(r, needles) for r in top]
    found = {r for r in rels if r}
    first = next((i for i, r in enumerate(rels, start=1) if r), None)
    # doc-level gain: only the first chunk of each relevant document earns credit
    seen: set[str] = set()
    dcg = 0.0
    for i, r in enumerate(rels, start=1):
        if r and r not in seen:
            seen.add(r)
            dcg += 1 / math.log2(i + 1)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(needles), k) + 1))
    return {
        "hit": 1.0 if found else 0.0,
        "recall": len(found) / len(needles) if needles else 0.0,
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
    }


class Judgement(BaseModel):
    faithfulness: int = Field(description="1-5: every claim in the answer is supported by the context")
    relevance: int = Field(description="1-5: the answer addresses the question")
    correctness: int = Field(description="1-5: agreement with the reference answer (3 if none given)")
    reasoning: str


async def judge(llm, question: str, answer: str, context: str, reference: str | None) -> Judgement:
    prompt = (
        f"<question>{question}</question>\n<context>\n{context}\n</context>\n"
        + (f"<reference_answer>{reference}</reference_answer>\n" if reference else "")
        + f"<answer>{answer}</answer>\n\nGrade the answer."
    )
    return await llm.aparse(system=JUDGE_SYSTEM, prompt=prompt, schema=Judgement, max_tokens=2000)


async def run_eval(service, dataset: Path, principal: Principal, *, generate: bool = False, k: int = 8) -> dict[str, Any]:
    rows = [json.loads(l) for l in dataset.read_text().splitlines() if l.strip()]
    per_q: list[dict[str, Any]] = []
    for row in rows:
        q = row["question"]
        answerable = row.get("answerable", True)
        t0 = time.perf_counter()
        plan, results = await service.retrieve(q, principal, top_k=k)
        rec: dict[str, Any] = {"question": q, "answerable": answerable,
                               "retrieval_ms": round((time.perf_counter() - t0) * 1000, 1),
                               "retrieved": [r.chunk.metadata.get("title") for r in results]}
        if answerable and row.get("relevant"):
            rec.update(retrieval_metrics(results, row["relevant"], k))
        if generate and service.llm is not None:
            ans = await service.answer(q, principal, use_cache=False)
            rec["answer"] = ans.answer
            rec["n_citations"] = len(ans.citations)
            abstained = not ans.grounded
            rec["abstention_correct"] = (abstained == (not answerable))
            if answerable and not abstained:
                j = await judge(service.llm, q, ans.answer, to_text_context(results), row.get("reference_answer"))
                rec.update(j.model_dump())
        per_q.append(rec)

    def avg(key: str) -> float | None:
        vals = [r[key] for r in per_q if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
        return round(statistics.mean(vals), 4) if vals else None

    summary: dict[str, Any] = {
        "n": len(per_q),
        f"hit@{k}": avg("hit"),
        f"recall@{k}": avg("recall"),
        "mrr": avg("mrr"),
        f"ndcg@{k}": avg("ndcg"),
        "retrieval_ms_p50": statistics.median([r["retrieval_ms"] for r in per_q]) if per_q else None,
    }
    if generate:
        ab = [r["abstention_correct"] for r in per_q if "abstention_correct" in r]
        summary.update({
            "faithfulness": avg("faithfulness"),
            "relevance": avg("relevance"),
            "correctness": avg("correctness"),
            "abstention_accuracy": round(sum(ab) / len(ab), 4) if ab else None,
            "avg_citations": avg("n_citations"),
        })
    return {"summary": summary, "questions": per_q}
