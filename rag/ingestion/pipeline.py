"""Offline indexing pipeline.

    discover -> load -> clean/normalise -> (PII redact) -> exact dedup -> near-dup
    -> chunk -> (contextualise with the LLM) -> embed (cached) -> upsert vectors + BM25
    -> register in catalogue -> persist atomically

Properties
----------
* Incremental: unchanged files (same content hash) are skipped; changed files
  replace their old chunks; files deleted from a synced folder can be pruned.
* Idempotent: deterministic doc/chunk ids, so re-runs converge to the same index.
* Fault-isolated: one bad file is logged in the job report, the batch continues.
* Parallel loading/chunking with a thread pool; writes serialised under a lock.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from rag.config import Settings
from rag.index import Index
from rag.ingestion.chunking import ChunkerConfig, chunk_document
from rag.ingestion.cleaning import jaccard, normalize, redact_pii, shingles, strip_repeated_lines
from rag.ingestion.loaders import UnsupportedFormat, load_bytes, supported_extensions
from rag.models import Chunk, Document, Section, sha256
from rag.observability import INGEST_CHUNKS, INGEST_DOCS, log_event

log = logging.getLogger(__name__)


@dataclass
class SourceItem:
    """One thing to ingest. ``source`` must be stable (path / URL / connector URI)."""

    source: str
    data: bytes
    filename: str
    tenant_id: str = "default"
    acl_groups: list[str] = field(default_factory=lambda: ["public"])
    metadata: dict[str, Any] = field(default_factory=dict)
    title: str | None = None


@dataclass
class IngestReport:
    added: int = 0
    updated: int = 0
    skipped_unchanged: int = 0
    skipped_duplicate: int = 0
    failed: int = 0
    deleted: int = 0
    chunks: int = 0
    pii_redactions: int = 0
    seconds: float = 0.0
    errors: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "errors"}


def doc_id_for(tenant_id: str, source: str) -> str:
    return sha256(f"{tenant_id}::{source}")[:24]


def raw_hash(item: SourceItem) -> str:
    return sha256(item.data + repr((sorted(item.acl_groups), sorted(item.metadata.items()), item.title)).encode())


class IngestionPipeline:
    def __init__(self, settings: Settings, index: Index, llm=None):
        self.s = settings
        self.index = index
        self.llm = llm  # only needed when contextual_chunking is on
        self.chunk_cfg = ChunkerConfig(
            strategy=settings.chunk_strategy,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            min_chunk_tokens=settings.min_chunk_tokens,
        )

    # ---- discovery ---------------------------------------------------------
    def iter_directory(
        self, root: Path, tenant_id: str = "default", acl_groups: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterable[SourceItem]:
        exts = supported_extensions()
        max_bytes = self.s.max_file_mb * 1024 * 1024
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in exts:
                continue
            if p.stat().st_size > max_bytes:
                log_event(log, "skipping oversized file", level=logging.WARNING, path=str(p))
                continue
            rel = p.relative_to(root)
            yield SourceItem(
                source=str(p.resolve()),
                data=p.read_bytes(),
                filename=p.name,
                tenant_id=tenant_id,
                acl_groups=acl_groups or ["public"],
                # top-level folder becomes a filterable "collection" facet
                metadata={**(metadata or {}), "collection": rel.parts[0] if len(rel.parts) > 1 else "root",
                          "path": str(rel)},
            )

    # ---- per-document processing (pure, parallelisable) -------------------
    def _prepare(self, item: SourceItem) -> tuple[Document, list[Chunk], int]:
        title, mime, sections = load_bytes(item.data, item.filename)
        sections = strip_repeated_lines(sections)
        pii = 0
        cleaned: list[Section] = []
        for sec in sections:
            text = normalize(sec.text)
            if self.s.redact_pii:
                text, found = redact_pii(text)
                pii += sum(found.values())
            if text:
                cleaned.append(sec.model_copy(update={"text": text}))
        if not cleaned:
            raise UnsupportedFormat("no extractable text")
        full = "\n\n".join(s.text for s in cleaned)
        doc = Document(
            doc_id=doc_id_for(item.tenant_id, item.source),
            source=item.source,
            title=item.title or title,
            mime_type=mime,
            sections=cleaned,
            # hash includes ACL + metadata so permission changes re-index
            content_hash=sha256(full + repr(sorted(item.acl_groups)) + repr(sorted(item.metadata.items()))),
            tenant_id=item.tenant_id,
            acl_groups=item.acl_groups,
            metadata=item.metadata,
        )
        chunks = chunk_document(doc, self.chunk_cfg)
        if self.s.contextual_chunking and self.llm is not None:
            self._contextualize(doc, chunks)
        return doc, chunks, pii

    def _contextualize(self, doc: Document, chunks: list[Chunk]) -> None:
        """Contextual retrieval: prepend an LLM-written situating sentence to the
        text that is embedded / BM25-indexed (not to the text shown to the model)."""
        from rag.generation.prompts import CONTEXTUALIZE_SYSTEM
        from rag.tokens import truncate_tokens

        doc_text = truncate_tokens(doc.full_text, 20000)
        for c in chunks:
            try:
                ctx = self.llm.complete(
                    system=CONTEXTUALIZE_SYSTEM,
                    prompt=f"<document>\n{doc_text}\n</document>\n\n<chunk>\n{c.text}\n</chunk>",
                    max_tokens=300,
                )
                c.embed_text = f"{ctx}\n\n{c.embed_text}"
                c.metadata["context"] = ctx
            except Exception as e:  # never fail ingestion on enrichment
                log_event(log, "contextualisation failed", level=logging.WARNING, chunk=c.chunk_id, error=str(e))

    # ---- main entry --------------------------------------------------------
    def run(self, items: Iterable[SourceItem], *, prune_missing_for: str | None = None,
            job_id: str | None = None) -> IngestReport:
        """Ingest items. If ``prune_missing_for`` is a tenant id, documents of that
        tenant whose source was not seen in this run are deleted (folder sync)."""
        t0 = time.perf_counter()
        report = IngestReport()
        items = list(items)
        seen_sources: set[str] = set()
        reg = self.index.registry

        # cheap pre-pass: skip byte-identical sources before parsing/embedding
        todo: list[SourceItem] = []
        for it in items:
            seen_sources.add(it.source)
            existing = reg.get_document(doc_id_for(it.tenant_id, it.source))
            if existing and existing["metadata"].get("_raw_hash") == raw_hash(it):
                report.skipped_unchanged += 1
                INGEST_DOCS.labels(status="unchanged").inc()
                continue
            todo.append(it)

        prepared: list[tuple[SourceItem, Document, list[Chunk], int]] = []
        with ThreadPoolExecutor(max_workers=self.s.ingest_workers) as pool:
            futs = {pool.submit(self._prepare, it): it for it in todo}
            for f in as_completed(futs):
                it = futs[f]
                try:
                    doc, chunks, pii = f.result()
                    prepared.append((it, doc, chunks, pii))
                except Exception as e:
                    report.failed += 1
                    report.errors.append({"source": it.source, "error": f"{type(e).__name__}: {e}"})
                    INGEST_DOCS.labels(status="failed").inc()
                    log_event(log, "ingest failed", level=logging.WARNING, source=it.source, error=str(e))

        prepared.sort(key=lambda x: x[0].source)  # deterministic order
        recent_shingles: list[tuple[str, set[int]]] = []
        with self.index.write_lock:
            for it, doc, chunks, pii in prepared:
                existing = reg.get_document(doc.doc_id)
                if existing and existing["content_hash"] == doc.content_hash:
                    report.skipped_unchanged += 1
                    INGEST_DOCS.labels(status="unchanged").inc()
                    continue
                # exact duplicate of another source within the tenant
                dup = reg.find_by_hash(doc.tenant_id, doc.content_hash)
                if dup and dup["doc_id"] != doc.doc_id:
                    report.skipped_duplicate += 1
                    INGEST_DOCS.labels(status="duplicate").inc()
                    continue
                # near-duplicate within this batch (e.g. v1/v2 copies of a policy)
                if self.s.near_dup_threshold < 1.0:
                    sh = shingles(doc.full_text)
                    if any(jaccard(sh, o) >= self.s.near_dup_threshold for _, o in recent_shingles):
                        report.skipped_duplicate += 1
                        INGEST_DOCS.labels(status="near_duplicate").inc()
                        continue
                    recent_shingles.append((doc.doc_id, sh))

                if existing:
                    self.index.vectors.delete_doc(doc.doc_id)
                    self.index.bm25.delete_doc(doc.doc_id)
                self.index.add_chunks(chunks)
                reg.upsert_document(
                    doc_id=doc.doc_id, tenant_id=doc.tenant_id, source=doc.source, title=doc.title,
                    content_hash=doc.content_hash, acl_groups=doc.acl_groups,
                    metadata={**doc.metadata, "_raw_hash": raw_hash(it)},
                    chunk_ids=[c.chunk_id for c in chunks],
                )
                report.updated += 1 if existing else 0
                report.added += 0 if existing else 1
                report.chunks += len(chunks)
                report.pii_redactions += pii
                INGEST_CHUNKS.inc(len(chunks))
                INGEST_DOCS.labels(status="updated" if existing else "added").inc()

            if prune_missing_for is not None:
                for source, doc_id in reg.sources_for_tenant(prune_missing_for).items():
                    if source not in seen_sources:
                        self.index.delete_doc(doc_id)
                        report.deleted += 1

            self.index.persist()

        report.seconds = round(time.perf_counter() - t0, 2)
        log_event(log, "ingestion finished", job_id=job_id, **report.as_dict())
        return report
