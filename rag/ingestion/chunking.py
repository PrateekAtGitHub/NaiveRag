"""Structure-aware, token-bounded chunking.

Strategies
----------
recursive : split on paragraph -> line -> sentence -> word boundaries until each
            piece fits ``chunk_size`` tokens, then greedily pack with overlap.
markdown  : same, but never merges across heading sections.
sentence  : pack whole sentences (good for FAQ / legal text).

Every chunk carries its heading path and page so that the LLM sees *where* the
text came from and citations can point at a page.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rag.models import Chunk, Document, Section, sha256
from rag.tokens import count_tokens

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_SEPARATORS = ["\n\n", "\n", "__SENT__", " "]


@dataclass
class ChunkerConfig:
    strategy: str = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64
    min_chunk_tokens: int = 20


def _split_on(text: str, sep: str) -> list[str]:
    if sep == "__SENT__":
        return _SENT_SPLIT.split(text)
    return text.split(sep)


def _recursive_split(text: str, size: int, seps: list[str]) -> list[str]:
    if count_tokens(text) <= size:
        return [text]
    if not seps:
        # Hard split by characters as a last resort (e.g. giant tokens / base64)
        approx = max(1, size * 3)
        return [text[i : i + approx] for i in range(0, len(text), approx)]
    sep, rest = seps[0], seps[1:]
    parts = [p for p in _split_on(text, sep) if p.strip()]
    if len(parts) <= 1:
        return _recursive_split(text, size, rest)
    out: list[str] = []
    for p in parts:
        out.extend(_recursive_split(p, size, rest) if count_tokens(p) > size else [p])
    return out


def _pack(pieces: list[str], size: int, overlap: int, joiner: str = "\n") -> list[str]:
    """Greedy packing with token overlap between consecutive chunks."""
    chunks: list[str] = []
    cur: list[tuple[str, int]] = []
    cur_tokens = 0
    for piece in pieces:
        t = count_tokens(piece)
        if cur and cur_tokens + t > size:
            chunks.append(joiner.join(p for p, _ in cur))
            # carry over trailing pieces as overlap
            carry: list[tuple[str, int]] = []
            carried = 0
            for p, pt in reversed(cur):
                if carried + pt > overlap:
                    break
                carry.insert(0, (p, pt))
                carried += pt
            cur, cur_tokens = carry, carried
        cur.append((piece, t))
        cur_tokens += t
    if cur:
        chunks.append(joiner.join(p for p, _ in cur))
    return chunks


def _section_groups(doc: Document, strategy: str) -> list[list[Section]]:
    """Which sections may be packed together into one chunk."""
    if strategy == "markdown":
        groups: list[list[Section]] = []
        for s in doc.sections:
            if groups and groups[-1][-1].heading_path == s.heading_path and groups[-1][-1].page == s.page:
                groups[-1].append(s)
            else:
                groups.append([s])
        return groups
    # recursive / sentence: keep pages and tables separate so metadata stays exact
    groups = []
    for s in doc.sections:
        if (
            groups
            and s.kind == "text"
            and groups[-1][-1].kind == "text"
            and groups[-1][-1].page == s.page
            and groups[-1][-1].heading_path == s.heading_path
        ):
            groups[-1].append(s)
        else:
            groups.append([s])
    return groups


def chunk_document(doc: Document, cfg: ChunkerConfig) -> list[Chunk]:
    chunks: list[Chunk] = []
    ordinal = 0
    for group in _section_groups(doc, cfg.strategy):
        text = "\n\n".join(s.text for s in group).strip()
        if not text:
            continue
        head = group[0]
        heading = " > ".join(head.heading_path)
        # reserve room for the contextual header added below
        header_budget = count_tokens(heading) + 16 if heading else 8
        size = max(64, cfg.chunk_size - header_budget)

        if cfg.strategy == "sentence":
            pieces = [p for p in _SENT_SPLIT.split(text) if p.strip()]
            pieces = [q for p in pieces for q in _recursive_split(p, size, _SEPARATORS[1:])]
            packed = _pack(pieces, size, cfg.chunk_overlap, joiner=" ")
        elif head.kind == "table":
            # tables: split by rows, repeat nothing, no overlap
            packed = _pack(text.split("\n"), size, 0)
        else:
            pieces = _recursive_split(text, size, _SEPARATORS)
            packed = _pack(pieces, size, cfg.chunk_overlap)

        for body in packed:
            body = body.strip()
            tc = count_tokens(body)
            if tc < cfg.min_chunk_tokens and chunks and chunks[-1].doc_id == doc.doc_id:
                # merge tiny tail into the previous chunk instead of dropping it
                prev = chunks[-1]
                prev.text = prev.text + "\n" + body
                prev.token_count += tc
                prev.embed_text = None
                continue
            header = f"Document: {doc.title}"
            if heading:
                header += f"\nSection: {heading}"
            chunk_id = sha256(f"{doc.doc_id}:{ordinal}:{body}")[:32]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    text=body,
                    embed_text=f"{header}\n\n{body}",
                    ordinal=ordinal,
                    token_count=tc,
                    tenant_id=doc.tenant_id,
                    acl_groups=doc.acl_groups,
                    metadata={
                        **doc.metadata,
                        "title": doc.title,
                        "source": doc.source,
                        "page": head.page,
                        "section": heading or None,
                        "kind": head.kind,
                    },
                )
            )
            ordinal += 1
    # re-derive embed_text for chunks whose body changed through tail merges
    for c in chunks:
        if c.embed_text is None:
            section = c.metadata.get("section")
            header = f"Document: {doc.title}" + (f"\nSection: {section}" if section else "")
            c.embed_text = f"{header}\n\n{c.text}"
    return chunks
