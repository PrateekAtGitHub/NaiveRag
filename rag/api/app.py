"""HTTP API.

    GET    /                     web chat UI
    GET    /healthz              liveness
    GET    /readyz               readiness (index loaded)
    GET    /metrics              Prometheus
    POST   /v1/query             RAG answer (JSON, or SSE when "stream": true)
    POST   /v1/search            retrieval only (debugging, other consumers)
    POST   /v1/documents         upload files -> async ingestion job   [writer]
    GET    /v1/jobs/{job_id}     ingestion job status                  [writer]
    GET    /v1/documents         list indexed documents
    GET    /v1/collections       collection facets visible to the caller (for UI filters)
    DELETE /v1/documents/{id}    remove a document everywhere          [writer]
    POST   /v1/feedback          thumbs up/down on an answer
"""
from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from rag.cache import RateLimiter
from rag.config import Settings, get_settings
from rag.generation.llm import BaseLLM, build_llm
from rag.index import Index
from rag.ingestion.pipeline import IngestionPipeline, SourceItem
from rag.ingestion.loaders import supported_extensions
from rag.models import Answer, Principal
from rag.observability import FEEDBACK, log_event, request_id_var, setup_logging
from rag.security import KeyStore
from rag.service import GuardrailViolation, RAGService

log = logging.getLogger(__name__)


# ---- request / response schemas ---------------------------------------------
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    history: list[Message] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict, description="Metadata filters, e.g. {'collection': 'hr'}")
    stream: bool = False
    use_cache: bool = True


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=8, ge=1, le=50)


class FeedbackRequest(BaseModel):
    request_id: str
    rating: Literal[-1, 1]
    comment: str | None = Field(default=None, max_length=2000)


def create_app(settings: Settings | None = None, index: Index | None = None, llm: BaseLLM | None | bool = None) -> FastAPI:
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(s.log_level, s.log_json)
        app.state.settings = s
        app.state.index = index or Index(s)
        if llm is False:
            app.state.llm = None
        else:
            app.state.llm = llm or build_llm(s)
        app.state.service = RAGService(s, app.state.index, app.state.llm)
        app.state.pipeline = IngestionPipeline(s, app.state.index, app.state.llm)
        app.state.keys = KeyStore(s.api_keys_file)
        app.state.limiter = RateLimiter(s.rate_limit_per_minute)
        if not s.auth_disabled and len(app.state.keys) == 0:
            log.warning("No API keys configured and auth is enabled: every request will be rejected.")
        if s.auth_disabled and s.env == "prod":
            raise RuntimeError("RAG_AUTH_DISABLED must not be set in prod")
        log_event(log, "service started", **app.state.index.health())
        yield

    app = FastAPI(title="Enterprise RAG", version="1.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["x-request-id"] = rid
        return response

    # ---- auth dependencies --------------------------------------------------
    def principal(request: Request, x_api_key: str | None = Header(default=None),
                  authorization: str | None = Header(default=None)) -> Principal:
        st = request.app.state
        if st.settings.auth_disabled:
            p = Principal(key_id="anonymous", tenant_id="default", groups=["*"], role="admin")
        else:
            raw = x_api_key or (authorization[7:] if authorization and authorization.lower().startswith("bearer ")
                                else None)
            p = st.keys.authenticate(raw)
            if p is None:
                raise HTTPException(401, "Invalid or missing API key")
        ok, retry = st.limiter.allow(p.key_id)
        if not ok:
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": str(retry)})
        return p

    def writer(p: Principal = Depends(principal)) -> Principal:
        if not p.can_write():
            raise HTTPException(403, "Writer role required")
        return p

    # ---- web UI -------------------------------------------------------------
    static_dir = Path(__file__).parent / "static"

    @app.get("/", include_in_schema=False)
    def ui():
        return FileResponse(static_dir / "index.html", headers={"Cache-Control": "no-cache"})

    # ---- ops ----------------------------------------------------------------
    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request):
        st = request.app.state
        return {"status": "ready", **st.index.health(),
                "formats": sorted(supported_extensions()), "max_file_mb": st.settings.max_file_mb}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ---- query --------------------------------------------------------------
    @app.post("/v1/query", response_model=Answer)
    async def query(req: QueryRequest, request: Request, p: Principal = Depends(principal)):
        svc: RAGService = request.app.state.service
        history = [m.model_dump() for m in req.history]
        if req.stream:
            async def sse():
                async for ev in svc.stream(req.query, p, history=history, filters=req.filters,
                                           use_cache=req.use_cache):
                    yield f"event: {ev['type']}\ndata: {json.dumps(ev, default=str)}\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        try:
            return await svc.answer(req.query, p, history=history, filters=req.filters, use_cache=req.use_cache)
        except GuardrailViolation as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            code = 422 if "refusal" in str(e) else 502
            raise HTTPException(code, str(e))

    @app.post("/v1/search")
    async def search(req: SearchRequest, request: Request, p: Principal = Depends(principal)):
        latency: dict[str, float] = {}
        plan, results = await request.app.state.service.retrieve(
            req.query, p, filters=req.filters, top_k=req.top_k, latency=latency)
        return {
            "queries": plan.variants,
            "latency_ms": latency,
            "results": [
                {"chunk_id": r.chunk.chunk_id, "doc_id": r.chunk.doc_id, "score": round(r.score, 4),
                 "scores": {k: round(v, 4) for k, v in r.scores.items()},
                 "text": r.chunk.text, "metadata": r.chunk.metadata}
                for r in results
            ],
        }

    # ---- documents ----------------------------------------------------------
    @app.post("/v1/documents", status_code=202)
    async def upload(
        request: Request, background: BackgroundTasks,
        files: list[UploadFile] = File(...),
        acl_groups: str = Form("public", description="Comma-separated groups allowed to read"),
        metadata: str = Form("{}", description="JSON object of metadata applied to every file"),
        p: Principal = Depends(writer),
    ):
        st = request.app.state
        try:
            meta = json.loads(metadata)
            assert isinstance(meta, dict)
        except Exception:
            raise HTTPException(400, "metadata must be a JSON object")
        groups = [g.strip() for g in acl_groups.split(",") if g.strip()] or ["public"]
        max_bytes = st.settings.max_file_mb * 1024 * 1024
        items = []
        allowed = supported_extensions()
        for f in files:
            ext = Path(f.filename or "").suffix.lower()
            if ext not in allowed:
                raise HTTPException(415, f"{f.filename}: unsupported format. Allowed: {', '.join(sorted(allowed))}")
            data = await f.read()
            if len(data) > max_bytes:
                raise HTTPException(413, f"{f.filename} exceeds {st.settings.max_file_mb} MB")
            items.append(SourceItem(source=f"upload://{p.tenant_id}/{f.filename}", data=data,
                                    filename=f.filename or "upload.txt", tenant_id=p.tenant_id,
                                    acl_groups=groups, metadata={**meta, "uploaded_by": p.key_id}))
        job_id = st.index.registry.create_job(p.tenant_id)

        def run():
            st.index.registry.update_job(job_id, "running")
            try:
                rep = st.pipeline.run(items, job_id=job_id)
                st.index.registry.update_job(job_id, "succeeded" if not rep.failed else "partial",
                                             rep.as_dict(), rep.errors)
            except Exception as e:
                log.exception("ingestion job failed")
                st.index.registry.update_job(job_id, "failed", errors=[{"error": str(e)}])

        background.add_task(run)
        return {"job_id": job_id, "files": len(items)}

    @app.get("/v1/jobs/{job_id}")
    def job(job_id: str, request: Request, p: Principal = Depends(writer)):
        j = request.app.state.index.registry.get_job(job_id)
        if not j or j["tenant_id"] != p.tenant_id:
            raise HTTPException(404, "job not found")
        return j

    @app.get("/v1/documents")
    def list_docs(request: Request, limit: int = 100, offset: int = 0, p: Principal = Depends(principal)):
        docs = request.app.state.index.registry.list_documents(p.tenant_id, min(limit, 500), offset)
        visible = [d for d in docs if "*" in p.groups or set(d["acl_groups"]) & set(p.groups)]
        return [{k: d[k] for k in ("doc_id", "title", "source", "acl_groups", "version", "indexed_at")}
                | {"chunks": len(d["chunk_ids"]), "collection": d["metadata"].get("collection") or "root"}
                for d in visible]

    @app.get("/v1/collections")
    def collections(request: Request, p: Principal = Depends(principal)):
        docs = request.app.state.index.registry.list_documents(p.tenant_id, 100000, 0)
        counts: dict[str, int] = {}
        for d in docs:
            if "*" in p.groups or set(d["acl_groups"]) & set(p.groups):
                c = d["metadata"].get("collection") or "root"
                counts[c] = counts.get(c, 0) + 1
        return [{"name": k, "documents": v} for k, v in sorted(counts.items())]

    @app.delete("/v1/documents/{doc_id}")
    def delete_doc(doc_id: str, request: Request, p: Principal = Depends(writer)):
        idx: Index = request.app.state.index
        d = idx.registry.get_document(doc_id)
        if not d or d["tenant_id"] != p.tenant_id:
            raise HTTPException(404, "document not found")
        with idx.write_lock:
            idx.delete_doc(doc_id)
            idx.persist()
        return {"deleted": doc_id}

    # ---- feedback -----------------------------------------------------------
    @app.post("/v1/feedback")
    def feedback(req: FeedbackRequest, request: Request, p: Principal = Depends(principal)):
        reg = request.app.state.index.registry
        if not reg.query_exists(req.request_id, p.tenant_id):
            raise HTTPException(404, "unknown request_id")
        reg.add_feedback(req.request_id, p.tenant_id, req.rating, req.comment)
        FEEDBACK.labels(rating="up" if req.rating > 0 else "down").inc()
        return {"status": "recorded"}

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse({"detail": "internal error", "request_id": request_id_var.get()}, status_code=500)

    return app


app = create_app()  # uvicorn rag.api.app:app
