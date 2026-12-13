"""Query understanding: conversational condensation, multi-query expansion, HyDE."""
from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from rag.generation.llm import BaseLLM as LLM
from rag.generation.prompts import HYDE_SYSTEM, REWRITE_SYSTEM
from rag.observability import log_event

log = logging.getLogger(__name__)


class RewrittenQuery(BaseModel):
    standalone_query: str = Field(description="Self-contained version of the user's latest message")
    alternatives: list[str] = Field(description="Alternative phrasings for recall")
    keywords: list[str] = Field(description="Exact identifiers / key terms to match lexically")
    needs_retrieval: bool = Field(
        description="False only for greetings / chit-chat that need no knowledge-base lookup"
    )


class QueryPlan(BaseModel):
    original: str
    standalone: str
    variants: list[str]          # all queries used for retrieval (standalone first)
    keyword_query: str           # query fed to BM25
    hyde_passage: str | None = None
    needs_retrieval: bool = True


def _format_history(history: list[dict[str, str]], max_turns: int) -> str:
    lines = []
    for m in history[-max_turns * 2 :]:
        lines.append(f"{m['role'].upper()}: {m['content'][:1500]}")
    return "\n".join(lines)


async def plan_query(
    llm: LLM | None,
    query: str,
    history: list[dict[str, str]],
    *,
    rewrite: bool,
    n_variants: int,
    hyde: bool,
    max_history_turns: int,
) -> QueryPlan:
    if llm is None or not (rewrite or n_variants or history):
        return QueryPlan(original=query, standalone=query, variants=[query], keyword_query=query)

    prompt = (
        (f"<conversation>\n{_format_history(history, max_history_turns)}\n</conversation>\n\n" if history else "")
        + f"<latest_message>\n{query}\n</latest_message>\n\n"
        + f"Produce the standalone query and up to {n_variants} alternatives."
    )
    try:
        rq = await llm.aparse(system=REWRITE_SYSTEM, prompt=prompt, schema=RewrittenQuery, max_tokens=2000)
    except Exception as e:
        # Degrade gracefully: retrieval still works on the raw query.
        log_event(log, "query rewrite failed; using raw query", level=logging.WARNING, error=str(e))
        return QueryPlan(original=query, standalone=query, variants=[query], keyword_query=query)

    standalone = rq.standalone_query.strip() or query
    variants = [standalone] + [a for a in rq.alternatives[:n_variants] if a.strip() and a != standalone]
    if query not in variants:
        variants.append(query)  # always keep the user's literal wording
    keyword_query = " ".join([standalone, *rq.keywords])

    hyde_passage = None
    if hyde and rq.needs_retrieval:
        try:
            hyde_passage = await _hyde(llm, standalone)
        except Exception as e:
            log_event(log, "HyDE failed", level=logging.WARNING, error=str(e))
    return QueryPlan(
        original=query,
        standalone=standalone,
        variants=variants,
        keyword_query=keyword_query,
        hyde_passage=hyde_passage,
        needs_retrieval=rq.needs_retrieval,
    )


class _Passage(BaseModel):
    passage: str


async def _hyde(llm: LLM, query: str) -> str:
    out = await llm.aparse(system=HYDE_SYSTEM, prompt=query, schema=_Passage, max_tokens=1000)
    return out.passage
