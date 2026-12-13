"""Structured logging, request correlation, Prometheus metrics, stage timers."""
from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
from contextlib import contextmanager
from typing import Iterator

from prometheus_client import Counter, Histogram

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO", json_logs: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        JsonFormatter() if json_logs else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)


def log_event(logger: logging.Logger, msg: str, level: int = logging.INFO, **fields) -> None:
    logger.log(level, msg, extra={"extra_fields": fields})


# ---- metrics ---------------------------------------------------------------
QUERY_COUNT = Counter("rag_queries_total", "Queries served", ["tenant", "status", "cached"])
STAGE_LATENCY = Histogram(
    "rag_stage_latency_seconds",
    "Latency per pipeline stage",
    ["stage"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
LLM_TOKENS = Counter("rag_llm_tokens_total", "LLM tokens", ["kind"])
INGEST_DOCS = Counter("rag_ingested_documents_total", "Documents processed", ["status"])
INGEST_CHUNKS = Counter("rag_ingested_chunks_total", "Chunks indexed")
GUARDRAIL_BLOCKS = Counter("rag_guardrail_blocks_total", "Requests blocked by guardrails", ["reason"])
FEEDBACK = Counter("rag_feedback_total", "User feedback", ["rating"])


@contextmanager
def timed(stage: str, sink: dict[str, float] | None = None) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        STAGE_LATENCY.labels(stage=stage).observe(elapsed)
        if sink is not None:
            sink[stage] = round(sink.get(stage, 0.0) + elapsed * 1000, 2)
