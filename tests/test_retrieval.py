import asyncio

from rag.ingestion.pipeline import SourceItem
from rag.models import Chunk, Principal, ScoredChunk
from rag.retrieval.hybrid import reciprocal_rank_fusion
from rag.service import RAGService


def _sc(cid, score):
    return ScoredChunk(chunk=Chunk(chunk_id=cid, doc_id="d", text=cid, ordinal=0, token_count=1), score=score)


def test_rrf_rewards_agreement_between_retrievers():
    dense = [_sc("a", 0.9), _sc("b", 0.8), _sc("c", 0.7)]
    sparse = [_sc("c", 12.0), _sc("a", 9.0)]
    fused = reciprocal_rank_fusion([("dense", 1.0, dense), ("sparse", 1.0, sparse)])
    assert [f.chunk.chunk_id for f in fused][:2] == ["a", "c"]
    assert fused[0].score == 1.0 and "dense" in fused[0].scores and "sparse" in fused[0].scores


def test_exact_identifier_is_found_by_hybrid(loaded_index, settings):
    svc = RAGService(settings, loaded_index, llm=None)
    _, res = asyncio.run(svc.retrieve("E-4012", Principal(key_id="t")))
    assert "E-4012" in res[0].chunk.text


def test_acl_and_tenant_isolation(pipeline, index, settings):
    pipeline.run([
        SourceItem(source="salaries", data=b"# Salaries\n\nThe CEO salary band is confidential level Z9.",
                   filename="s.md", acl_groups=["exec"]),
        SourceItem(source="other-tenant", data=b"# Other\n\nTenant B secret: the CEO salary band is Q7.",
                   filename="o.md", tenant_id="tenant-b"),
        SourceItem(source="handbook", data=b"# Handbook\n\nThe office opens at 9am every weekday.",
                   filename="h.md"),
    ])
    svc = RAGService(settings, index, llm=None)
    q = "CEO salary band"

    _, public = asyncio.run(svc.retrieve(q, Principal(key_id="u", groups=["public"])))
    assert all("salary" not in r.chunk.text for r in public)

    _, exec_ = asyncio.run(svc.retrieve(q, Principal(key_id="e", groups=["public", "exec"])))
    assert any("Z9" in r.chunk.text for r in exec_)
    assert all("Q7" not in r.chunk.text for r in exec_)

    _, other = asyncio.run(svc.retrieve(q, Principal(key_id="b", tenant_id="tenant-b")))
    assert other and all(r.chunk.tenant_id == "tenant-b" for r in other)


def test_metadata_filter(loaded_index, settings):
    svc = RAGService(settings, loaded_index, llm=None)
    _, res = asyncio.run(svc.retrieve("policy", Principal(key_id="t"), filters={"collection": "finance"}))
    assert res and all(r.chunk.metadata["collection"] == "finance" for r in res)


def test_abstention_gate_needs_good_dense_or_strong_keyword_match(loaded_index, settings):
    svc = RAGService(settings, loaded_index, llm=None)
    p = Principal(key_id="t")
    # Calibrate like production: dense gate unreachable for the hash embedder,
    # so only a strong BM25 match can open the gate.
    settings.abstain_min_dense = 0.99
    settings.abstain_min_sparse = 8.0
    _, strong = asyncio.run(svc.retrieve("E-4012 payment gateway token expired", p))
    assert strong and "E-4012" in strong[0].chunk.text
    _, weak = asyncio.run(svc.retrieve("company stock ticker symbol", p))
    assert weak == []
