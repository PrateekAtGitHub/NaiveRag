from __future__ import annotations

from pathlib import Path

import pytest

from rag.config import Settings
from rag.embeddings import HashEmbedder
from rag.index import Index
from rag.ingestion.pipeline import IngestionPipeline

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


class FakeLLM:
    """Deterministic stand-in for the Gemini wrapper: no network, no cost."""

    def __init__(self, answer="Full-time employees get 25 days of annual leave [1].", refuse=False):
        self.answer, self.refuse = answer, refuse
        self.calls: list[dict] = []

    async def aparse(self, *, system, prompt, schema, max_tokens=4000):
        raise RuntimeError("no structured output in tests")  # exercises graceful degradation

    def complete(self, *, system, prompt, max_tokens=1000):
        return "context"

    async def stream_answer(self, *, system, messages):
        from rag.generation.llm import LLMRefusal

        self.calls.append({"system": system, "messages": messages})
        if self.refuse:
            raise LLMRefusal("cyber", "declined")
        for word in self.answer.split(" "):
            yield {"type": "text", "text": word + " "}
        yield {"type": "done", "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 5},
               "model": "fake"}


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path, embedding_provider="hash", query_rewrite=False, multi_query=0,
        auth_disabled=True, log_json=False, ingest_workers=2, near_dup_threshold=0.9,
        # gate calibrated for the weak offline hash embedder: any real keyword match passes
        abstain_min_dense=0.2, abstain_min_sparse=0.5,
    )


@pytest.fixture
def index(settings) -> Index:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    return Index(settings, embedder=HashEmbedder(settings.embedding_dim))


@pytest.fixture
def pipeline(settings, index) -> IngestionPipeline:
    return IngestionPipeline(settings, index)


@pytest.fixture
def loaded_index(pipeline, index):
    pipeline.run(pipeline.iter_directory(SAMPLES, acl_groups=["public"]))
    return index
