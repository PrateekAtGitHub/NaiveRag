"""Input / output guardrails.

These are deterministic, low-latency checks. They complement (not replace)
the model's own safety behaviour and the "documents are data" system prompt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rag.ingestion.cleaning import redact_pii
from rag.observability import GUARDRAIL_BLOCKS

_INJECTION_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules|prompts?)",
        r"disregard (the )?(system|previous) (prompt|instructions)",
        r"you are now (in )?(developer|dan|jailbreak) mode",
        r"reveal (your|the) (system prompt|hidden instructions)",
        r"print (your|the) (system prompt|instructions) verbatim",
    )
]


@dataclass
class GuardResult:
    ok: bool
    reason: str | None = None
    text: str = ""


def check_query(query: str, max_chars: int) -> GuardResult:
    q = query.strip()
    if not q:
        GUARDRAIL_BLOCKS.labels(reason="empty").inc()
        return GuardResult(False, "Query is empty.")
    if len(q) > max_chars:
        GUARDRAIL_BLOCKS.labels(reason="too_long").inc()
        return GuardResult(False, f"Query exceeds {max_chars} characters.")
    for p in _INJECTION_PATTERNS:
        if p.search(q):
            GUARDRAIL_BLOCKS.labels(reason="prompt_injection").inc()
            return GuardResult(False, "The request looks like an attempt to override system instructions.")
    return GuardResult(True, text=q)


def flag_injected_context(text: str) -> bool:
    """True if a retrieved chunk contains instruction-like text (indirect injection).
    Flagged chunks are still usable as data but are wrapped with a warning."""
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def scrub_output(text: str, redact: bool) -> str:
    """Optional last-line PII scrub on generated answers."""
    return redact_pii(text)[0] if redact else text
