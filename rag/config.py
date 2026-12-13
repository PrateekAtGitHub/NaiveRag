"""Centralised, environment-driven configuration.

Every setting can be overridden with an environment variable prefixed ``RAG_``
(e.g. ``RAG_CHUNK_SIZE=600``) or in a ``.env`` file. Nested groups are not used
on purpose: flat env vars are easiest to manage in Kubernetes / ECS.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # ---- general ---------------------------------------------------------
    env: Literal["dev", "staging", "prod"] = "dev"
    data_dir: Path = Path("./var")
    log_level: str = "INFO"
    log_json: bool = True

    # ---- LLM (Google Gemini) ---------------------------------------------
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY", "RAG_GEMINI_API_KEY")
    )
    gemini_model: str = "gemini-3.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    llm_max_tokens: int = 16000
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    # Effort for cheap auxiliary calls (query rewriting, HyDE, contextualisation)
    llm_aux_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 3

    # ---- embeddings ------------------------------------------------------
    embedding_provider: Literal["sentence_transformers", "voyage", "gemini", "hash"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384  # hash provider size; Gemini output_dimensionality (e.g. 768)
    embedding_batch_size: int = 64
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # ---- vector store ----------------------------------------------------
    vector_store: Literal["local", "qdrant"] = "local"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection: str = "documents"

    # ---- ingestion -------------------------------------------------------
    chunk_strategy: Literal["recursive", "markdown", "sentence"] = "recursive"
    chunk_size: int = 512          # tokens
    chunk_overlap: int = 64        # tokens
    min_chunk_tokens: int = 20
    redact_pii: bool = False
    near_dup_threshold: float = 0.95   # Jaccard on shingles; 1.0 disables
    contextual_chunking: bool = False  # LLM-written context header per chunk (costly)
    ingest_workers: int = 4
    max_file_mb: int = 50

    # ---- retrieval -------------------------------------------------------
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    dense_top_k: int = 40
    sparse_top_k: int = 40
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    query_rewrite: bool = True
    multi_query: int = 3          # number of LLM paraphrases (0 disables)
    hyde: bool = False
    reranker: Literal["none", "cross_encoder", "llm"] = "none"
    reranker_model: str = "BAAI/bge-reranker-base"
    rerank_top_n: int = 20
    mmr_lambda: float = 0.7       # 1.0 = pure relevance
    final_top_k: int = 8
    min_relevance: float = 0.0    # drop fused results below this (post-normalisation)
    # Abstention gate: return nothing (the LLM is not called) unless the best dense
    # cosine >= abstain_min_dense OR the best BM25 score >= abstain_min_sparse (strong
    # exact-term match, e.g. an error code). Embedding-model specific: tune with `rag eval`
    # (~0.6 for gemini-embedding-001, ~0.4 for bge-small).
    abstain_min_dense: float = 0.2
    abstain_min_sparse: float = 8.0
    context_token_budget: int = 12000
    neighbor_expansion: int = 0   # attach N adjacent chunks for context

    # ---- serving ---------------------------------------------------------
    api_keys_file: Path | None = None   # YAML: key -> {tenant, groups, role}
    auth_disabled: bool = False         # dev only
    rate_limit_per_minute: int = 60
    cache_ttl_s: int = 3600
    cache_max_entries: int = 5000
    max_query_chars: int = 4000
    max_history_turns: int = 6
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.sqlite3"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.index_dir.mkdir(parents=True, exist_ok=True)
    return s
