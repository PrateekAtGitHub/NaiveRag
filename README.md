# Enterprise RAG

A production-grade Retrieval-Augmented Generation service: an **offline indexing pipeline** that turns
documents into a hybrid (vector + keyword) index, and an **online query pipeline** that answers questions
with Google Gemini, grounded in your documents, with source citations, document-level access control and tenant isolation.

```
                       OFFLINE INDEXING (CLI / API upload / cron)
 ┌──────────┐  ┌────────┐  ┌──────────────┐  ┌────────┐  ┌──────────┐  ┌──────────┐  ┌───────────────────┐
 │ discover │→ │  load  │→ │ clean / PII  │→ │ dedup  │→ │  chunk   │→ │ (context │→ │ embed (cached)     │
 │ + skip   │  │ pdf,docx│  │ boilerplate  │  │ exact +│  │ structure│  │  header  │  │ → vectors + BM25   │
 │ unchanged│  │ html,md…│  │ normalise    │  │ near   │  │ + tokens │  │  Gemini) │  │ → registry, atomic │
 └──────────┘  └────────┘  └──────────────┘  └────────┘  └──────────┘  └──────────┘  └───────────────────┘

                       ONLINE QUERY (FastAPI, SSE streaming)
 auth → rate limit → guardrails → cache ─hit→ answer
                                    │miss
   query planning (Gemini: condense history, multi-query, HyDE)
   → hybrid retrieval, ACL pre-filtered: dense × N queries + BM25 → weighted RRF
   → relevance gate (abstain, no LLM call) → rerank → MMR → neighbour expansion → token budget
   → Gemini over numbered documents (inline [n] citations), streamed
   → citation mapping → PII scrub → cache + audit log + metrics → feedback loop
```

## Features

### Offline indexing
| Concern | Implementation |
|---|---|
| Formats | PDF (page-aware), DOCX (headings, tables), HTML (boilerplate stripped, tables kept), Markdown (heading tree), TXT, CSV/TSV (row → key: value), JSON/JSONL. Add more with `@register` in [loaders.py](rag/ingestion/loaders.py) |
| Cleaning | Unicode NFKC, control characters, de-hyphenation, whitespace, repeated page header/footer removal |
| PII | Regex redaction (email, phone, SSN, card, IP, API keys) behind `RAG_REDACT_PII`; can be swapped for Presidio/Comprehend |
| Dedup | Exact (content hash per tenant) and near-duplicate (shingle Jaccard) |
| Chunking | Token-bounded, structure-aware (`recursive` / `markdown` / `sentence`), overlap, tables kept whole by row, tiny tails merged, title + section header added to the embedded text |
| Contextual retrieval | Optional: Gemini writes a context line for each chunk (`RAG_CONTEXTUAL_CHUNKING`) |
| Embeddings | Gemini (`gemini-embedding-001`), sentence-transformers (bge), Voyage, or a hash fallback; persistent embedding cache so re-indexing is cheap |
| Stores | Embedded numpy store (atomic writes, hot reload) or Qdrant (HNSW + payload indexes); BM25 sparse index |
| Incremental | Unchanged files skipped before parsing; changed files replace their old chunks; `--prune` deletes docs removed from the source; `--rebuild` starts over |
| Governance | Per-document tenant and ACL groups, metadata facets, versioned registry (SQLite; Postgres-ready schema), job tracking, per-file error isolation |

### Online query
| Concern | Implementation |
|---|---|
| Auth | API keys stored only as SHA-256 hashes, constant-time compare; each key maps to tenant, groups and role (reader/writer/admin) |
| Access control | Tenant + ACL **pre-filtering** inside the vector and BM25 search, so restricted users still get a full top-k |
| Guardrails | Length/empty checks, prompt-injection patterns on queries, indirect-injection flagging on retrieved chunks, "documents are data" system prompt |
| Query understanding | History condensation, multi-query paraphrases, keyword extraction, optional HyDE. Gemini structured outputs (JSON schema); falls back to the raw query if this step fails |
| Retrieval | Dense (one search per query variant) + BM25, merged with weighted Reciprocal Rank Fusion; metadata filters |
| Abstention | An absolute relevance gate: if nothing relevant is found, the system answers "not found" without calling the LLM |
| Ranking | Cross-encoder or Gemini reranker (optional), MMR diversity, neighbour-chunk expansion, token budget |
| Generation | Gemini (`RAG_GEMINI_MODEL`), streamed. Documents are numbered in the prompt and cited inline as `[n]`; markers are mapped back to sources. Blocked/safety responses are reported as refusals; transient errors (429/5xx) retried by the SDK |
| Caching | Response cache keyed by tenant + groups + filters + normalised query + **index version**, so answers are never shared across permission levels and are invalidated when documents change |
| Ops | JSON logs with request IDs, Prometheus metrics (per-stage latency, tokens, cache hits, guardrail blocks, feedback), `/healthz` and `/readyz`, audit log of every query, thumbs up/down feedback |
| Quality | Eval harness: hit@k, recall@k, MRR, nDCG, plus optional Gemini-as-judge faithfulness/relevance/correctness and abstention accuracy. CI gate fails the build on retrieval regressions |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                     # add local-models for bge embeddings + cross-encoder
cp .env.example .env

# put GEMINI_API_KEY=... in .env (https://aistudio.google.com/apikey)

# Offline: index a folder (top-level sub-folders become a "collection" filter facet)
python -m rag.cli ingest data/sample_docs --groups public

# Query from the terminal (streams the answer with sources)
python -m rag.cli query "How many days of annual leave do I get, and can I carry them over?"
python -m rag.cli search "E-4012"           # retrieval only, shows per-retriever scores

# Evaluate
python -m rag.cli eval data/eval/golden.jsonl            # retrieval metrics
python -m rag.cli eval data/eval/golden.jsonl --generate # + answer quality (uses tokens)

# Serve
python -m rag.cli keygen --key-id me --groups public --role writer   # paste output into deploy/api_keys.yaml
python -m rag.cli serve
```

No model download or API key is needed for development and tests: `RAG_EMBEDDING_PROVIDER=hash` and the test suite's fake LLM run fully offline (`pytest -q`).

## LLM and embeddings

One Google AI Studio key (`GEMINI_API_KEY` in `.env`) powers both answer generation and,
with `RAG_EMBEDDING_PROVIDER=gemini`, embeddings (`gemini-embedding-001`, `RAG_EMBEDDING_DIM=768`).
After changing the embedding provider or dimension, re-index with `rag ingest <folder> --rebuild`.
To add another LLM provider, subclass `BaseLLM` in [rag/generation/llm.py](rag/generation/llm.py).

## API

```bash
H='x-api-key: rag_...'
# Answer (JSON)
curl -s localhost:8000/v1/query -H "$H" -H 'content-type: application/json' \
  -d '{"query":"What is the hotel limit?","filters":{"collection":"finance"}}'
# Answer (Server-Sent Events: meta → text/citation… → done)
curl -N localhost:8000/v1/query -H "$H" -H 'content-type: application/json' \
  -d '{"query":"and for taxis?","stream":true,"history":[{"role":"user","content":"What is the hotel limit?"},{"role":"assistant","content":"USD 250 per night."}]}'
# Upload documents (writer role) → async job
curl -s localhost:8000/v1/documents -H "$H" -F files=@policy.pdf -F acl_groups=hr -F 'metadata={"department":"hr"}'
curl -s localhost:8000/v1/jobs/<job_id> -H "$H"
curl -s localhost:8000/v1/documents -H "$H"
curl -s -X DELETE localhost:8000/v1/documents/<doc_id> -H "$H"
curl -s localhost:8000/v1/feedback -H "$H" -H 'content-type: application/json' -d '{"request_id":"...","rating":1}'
```

OpenAPI docs: `http://localhost:8000/docs`.

### Web chat UI

Open `http://localhost:8000/` once the server is running. It is a single static page
([rag/api/static/index.html](rag/api/static/index.html)) with no build step or external assets:
streamed answers, clickable `[n]` citations linked to source cards, follow-up questions
(conversation history), a collection filter, thumbs up/down feedback (stored via `/v1/feedback`),
a stop button, and an optional API-key field (saved in the browser) for servers with auth enabled.

The **Documents** button opens a panel to upload files (drag-and-drop or picker; PDF, DOCX, HTML,
Markdown, TXT, CSV, JSON), choose their collection and access groups, watch indexing finish, and
list or delete indexed documents. Uploading a file with the same name again replaces the old version.
Uploads and deletes need a key with the `writer` role when auth is enabled.

## Configuration

All settings live in [rag/config.py](rag/config.py) and can be overridden with `RAG_*` environment variables. Most important:

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | — | Google AI Studio key, in `.env` |
| `RAG_GEMINI_MODEL` | `gemini-3.5-flash` | any Gemini model your key can use |
| `RAG_EMBEDDING_PROVIDER` / `_MODEL` | `sentence_transformers` / `BAAI/bge-small-en-v1.5` | Changing the model requires `ingest --rebuild` |
| `RAG_VECTOR_STORE` | `local` | `qdrant` for multi-replica serving |
| `RAG_CHUNK_STRATEGY` / `_SIZE` / `_OVERLAP` | `recursive` / 512 / 64 | in tokens |
| `RAG_RETRIEVAL_MODE` | `hybrid` | `dense` / `sparse` |
| `RAG_MULTI_QUERY`, `RAG_HYDE` | 3, false | recall vs latency/cost |
| `RAG_RERANKER` | `none` | `cross_encoder` recommended in production |
| `RAG_ABSTAIN_MIN_DENSE` / `_SPARSE` | 0.2 / 8.0 | "Not found" gate: needs a good embedding match or a strong keyword match. Tune with the eval set (≈0.6 for Gemini embeddings) |
| `RAG_FINAL_TOP_K`, `RAG_CONTEXT_TOKEN_BUDGET` | 8, 12000 | |

## Production deployment

```bash
docker compose up -d qdrant api
docker compose run --rm indexer          # or schedule it (cron / Airflow / K8s CronJob) with --prune
```

* **Scaling**: the API is stateless apart from the in-process cache and rate limiter. With Qdrant, run N replicas behind a load balancer. Move the cache and rate limiter to Redis (the interfaces in [cache.py](rag/cache.py) are small) and the registry to Postgres.
* **Indexing at scale**: run `rag.cli ingest` as a batch job; it is incremental and idempotent. For very large corpora, shard sources across workers. Chunk IDs are deterministic, so parallel writers converge.
* **Security**: keep `deploy/api_keys.yaml` in a secret store; set `RAG_ENV=prod` (refuses `RAG_AUTH_DISABLED`); restrict `RAG_CORS_ORIGINS`. For SSO, replace `KeyStore.authenticate` with OIDC/JWT validation that maps claims to `Principal`.
* **Observability**: scrape `/metrics`; alert on `rag_stage_latency_seconds{stage="generation"}`, error/refusal rates, and the share of ungrounded answers; review downvoted answers in the `feedback` and `query_log` tables.

## Extension points (not included)

* OCR for scanned PDFs (hook marked in `load_pdf`), and source connectors (SharePoint, Confluence, S3, Google Drive). A connector only needs to yield `SourceItem`s.
* Redis cache/limiter backends and a Postgres registry.
* Semantic (embedding-similarity) response cache.

## Layout

```
rag/
  config.py           settings (env-driven)
  models.py           Document, Chunk, Principal, Answer…
  ingestion/          loaders, cleaning, chunking, registry, pipeline   ← offline
  embeddings.py       providers + persistent cache
  stores/             local vector store, Qdrant, BM25
  index.py            keeps vectors / BM25 / registry consistent
  retrieval/          query planning, hybrid + RRF + MMR, rerankers, context assembly
  generation/         Gemini wrapper, LLM interface, prompts
  service.py          online query orchestration                         ← online
  guardrails.py cache.py security.py observability.py
  api/app.py          FastAPI
  evaluation/         metrics + LLM judge
  cli.py
tests/                offline test suite (fake LLM)
data/                 sample corpus + golden eval set
```
