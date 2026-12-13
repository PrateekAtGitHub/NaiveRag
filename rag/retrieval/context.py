"""Context assembly: neighbour expansion, token budgeting, numbered document context."""
from __future__ import annotations

from rag.index import Index
from rag.models import Chunk, ScoredChunk
from rag.tokens import count_tokens


def expand_neighbors(index: Index, results: list[ScoredChunk], n: int) -> list[ScoredChunk]:
    """Merge each hit with its N adjacent chunks so the model sees surrounding context."""
    if n <= 0:
        return results
    out: list[ScoredChunk] = []
    for sc in results:
        c = sc.chunk
        ords = [o for o in range(c.ordinal - n, c.ordinal + n + 1) if o != c.ordinal and o >= 0]
        nbrs = {x.ordinal: x for x in index.vectors.neighbors(c.doc_id, ords)}
        before = [nbrs[o].text for o in sorted(nbrs) if o < c.ordinal]
        after = [nbrs[o].text for o in sorted(nbrs) if o > c.ordinal]
        merged = "\n".join([*before, c.text, *after])
        out.append(ScoredChunk(
            chunk=c.model_copy(update={"text": merged, "token_count": count_tokens(merged)}),
            score=sc.score, scores=sc.scores,
        ))
    return out


def fit_budget(results: list[ScoredChunk], budget: int) -> list[ScoredChunk]:
    picked, used = [], 0
    for sc in results:
        if used + sc.chunk.token_count > budget:
            continue
        picked.append(sc)
        used += sc.chunk.token_count
    return picked


def chunk_title(i: int, c: Chunk) -> str:
    title = c.metadata.get("title") or c.doc_id
    parts = [f"[{i}] {title}"]
    if c.metadata.get("section"):
        parts.append(str(c.metadata["section"]))
    if c.metadata.get("page"):
        parts.append(f"p.{c.metadata['page']}")
    return " — ".join(parts)


def to_text_context(results: list[ScoredChunk]) -> str:
    return "\n\n".join(
        f"<document index=\"{i}\" title=\"{chunk_title(i, sc.chunk)}\">\n{sc.chunk.text}\n</document>"
        for i, sc in enumerate(results, start=1)
    )
