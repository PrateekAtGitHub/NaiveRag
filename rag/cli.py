"""Command line: offline indexing, ad-hoc querying, evaluation, key management.

    python -m rag.cli ingest ./docs --tenant acme --groups public,hr [--prune] [--rebuild]
    python -m rag.cli query "What is the refund policy?" [--groups hr]
    python -m rag.cli search "error E1234"
    python -m rag.cli eval data/eval/golden.jsonl [--generate]
    python -m rag.cli keygen --key-id portal --tenant acme --groups public,hr --role reader
    python -m rag.cli serve
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path


def _settings():
    from rag.config import get_settings
    from rag.observability import setup_logging

    s = get_settings()
    setup_logging(s.log_level, json_logs=False)
    return s


def cmd_ingest(a):
    s = _settings()
    if a.rebuild:
        shutil.rmtree(s.index_dir, ignore_errors=True)
        s.db_path.unlink(missing_ok=True)
        s.index_dir.mkdir(parents=True, exist_ok=True)
    from rag.index import Index
    from rag.ingestion.pipeline import IngestionPipeline

    llm = None
    if s.contextual_chunking:
        from rag.generation.llm import build_llm

        llm = build_llm(s)
    index = Index(s)
    pipe = IngestionPipeline(s, index, llm)
    metadata = json.loads(a.metadata) if a.metadata else {}
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    items = pipe.iter_directory(Path(a.path), tenant_id=a.tenant, acl_groups=groups, metadata=metadata)
    rep = pipe.run(items, prune_missing_for=a.tenant if a.prune else None)
    print(json.dumps(rep.as_dict(), indent=2))
    for e in rep.errors:
        print(f"  ERROR {e['source']}: {e['error']}", file=sys.stderr)
    return 1 if rep.failed and not (rep.added or rep.updated or rep.skipped_unchanged) else 0


def _service(s, use_llm=True):
    from rag.index import Index
    from rag.service import RAGService

    llm = None
    if use_llm:
        from rag.generation.llm import build_llm

        llm = build_llm(s)
    return RAGService(s, Index(s), llm)


def _principal(a):
    from rag.models import Principal

    return Principal(key_id="cli", tenant_id=a.tenant, groups=[g for g in a.groups.split(",") if g])


def cmd_query(a):
    s = _settings()
    svc = _service(s)

    async def run():
        sources = []
        async for ev in svc.stream(a.question, _principal(a), use_cache=False):
            if ev["type"] == "meta":
                sources = ev["sources"]
            elif ev["type"] == "text":
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "error":
                print(f"\n[error] {ev['code']}: {ev['message']}", file=sys.stderr)
                return 1
            elif ev["type"] == "done":
                ans = ev["answer"]
                print("\n\nSources:")
                for c in ans["citations"] or sources:
                    page = f" p.{c['page']}" if c.get("page") else ""
                    print(f"  [{c['index']}] {c['title']}{page} — {c['source']}")
                print(f"\nlatency_ms={ans['latency_ms']} usage={ans['usage']}")
        return 0

    return asyncio.run(run())


def cmd_search(a):
    s = _settings()
    if a.no_llm:
        s.query_rewrite = False
    svc = _service(s, use_llm=not a.no_llm)

    async def run():
        plan, res = await svc.retrieve(a.question, _principal(a), top_k=a.k)
        print("queries:", plan.variants)
        for r in res:
            md = r.chunk.metadata
            print(f"\n{r.score:.3f} {md.get('title')} §{md.get('section') or '-'} p{md.get('page') or '-'} "
                  f"{ {k: round(v, 3) for k, v in r.scores.items()} }")
            print("   ", r.chunk.text[:300].replace("\n", " "))
        return 0

    return asyncio.run(run())


def cmd_eval(a):
    s = _settings()
    from rag.evaluation.evaluate import run_eval

    if a.no_llm:
        s.query_rewrite = False
    svc = _service(s, use_llm=not a.no_llm)
    report = asyncio.run(run_eval(svc, Path(a.dataset), _principal(a), generate=a.generate, k=a.k))
    print(json.dumps(report["summary"], indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2, default=str))
        print(f"full report written to {a.out}")
    return 0


def cmd_keygen(a):
    from rag.security import generate_key

    raw, digest = generate_key()
    print("API key (give to the client, shown once):", raw)
    print("Add to api_keys.yaml:")
    print(f"  - key_sha256: \"{digest}\"\n    key_id: {a.key_id}\n    tenant: {a.tenant}\n"
          f"    groups: [{', '.join(g for g in a.groups.split(',') if g)}]\n    role: {a.role}")
    return 0


def cmd_serve(a):
    import uvicorn

    uvicorn.run("rag.api.app:app", host=a.host, port=a.port, workers=a.workers, log_config=None)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_principal(sp):
        sp.add_argument("--tenant", default="default")
        sp.add_argument("--groups", default="public")

    sp = sub.add_parser("ingest", help="index a folder (incremental)")
    sp.add_argument("path")
    add_principal(sp)
    sp.add_argument("--metadata", help="JSON metadata applied to every document")
    sp.add_argument("--prune", action="store_true", help="delete indexed docs no longer present in the folder")
    sp.add_argument("--rebuild", action="store_true", help="drop the index and re-ingest from scratch")
    sp.set_defaults(fn=cmd_ingest)

    sp = sub.add_parser("query", help="ask a question (streams the answer)")
    sp.add_argument("question")
    add_principal(sp)
    sp.set_defaults(fn=cmd_query)

    sp = sub.add_parser("search", help="retrieval only")
    sp.add_argument("question")
    sp.add_argument("-k", type=int, default=8)
    sp.add_argument("--no-llm", action="store_true", help="skip LLM query rewriting")
    add_principal(sp)
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("eval", help="evaluate retrieval (and optionally answers) on a golden set")
    sp.add_argument("dataset")
    sp.add_argument("-k", type=int, default=8)
    sp.add_argument("--generate", action="store_true", help="also generate + LLM-judge answers (costs tokens)")
    sp.add_argument("--no-llm", action="store_true", help="retrieval-only eval without query rewriting")
    sp.add_argument("--out")
    add_principal(sp)
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("keygen", help="create an API key")
    sp.add_argument("--key-id", required=True)
    sp.add_argument("--tenant", default="default")
    sp.add_argument("--groups", default="public")
    sp.add_argument("--role", default="reader", choices=["reader", "writer", "admin"])
    sp.set_defaults(fn=cmd_keygen)

    sp = sub.add_parser("serve", help="run the HTTP API")
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--workers", type=int, default=1)
    sp.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
