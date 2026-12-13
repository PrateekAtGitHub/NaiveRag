"""Google Gemini provider, using the ``google-genai`` SDK.

Documents are numbered in the prompt and the model cites them inline as [n];
the service maps those markers back to sources.
"""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, TypeVar

from pydantic import BaseModel

from rag.config import Settings
from rag.generation.llm import BaseLLM, LLMRefusal
from rag.observability import LLM_TOKENS

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_BLOCKED = {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION"}


def _usage(meta: Any) -> dict[str, int]:
    if meta is None:
        return {}
    out = {
        "input_tokens": getattr(meta, "prompt_token_count", 0) or 0,
        "output_tokens": (getattr(meta, "candidates_token_count", 0) or 0)
        + (getattr(meta, "thoughts_token_count", 0) or 0),
        "cache_read_input_tokens": getattr(meta, "cached_content_token_count", 0) or 0,
    }
    for k, v in out.items():
        if v:
            LLM_TOKENS.labels(kind=k).inc(v)
    return out


def _finish_name(resp: Any) -> str | None:
    cands = getattr(resp, "candidates", None) or []
    fr = getattr(cands[0], "finish_reason", None) if cands else None
    return getattr(fr, "name", None) or (str(fr) if fr else None)


def _check_blocked(resp: Any) -> None:
    fb = getattr(resp, "prompt_feedback", None)
    if fb is not None and getattr(fb, "block_reason", None):
        raise LLMRefusal(str(getattr(fb.block_reason, "name", fb.block_reason)), getattr(fb, "block_reason_message", None))
    name = _finish_name(resp)
    if name in _BLOCKED:
        raise LLMRefusal(name.lower(), None)


def _text(resp: Any) -> str:
    """Concatenate text parts, skipping thought parts (``resp.text`` warns on mixed parts)."""
    cands = getattr(resp, "candidates", None) or []
    if not cands or not getattr(cands[0], "content", None) or not cands[0].content.parts:
        return ""
    return "".join(p.text for p in cands[0].content.parts if getattr(p, "text", None) and not getattr(p, "thought", False))


class GeminiLLM(BaseLLM):

    def __init__(self, settings: Settings):
        from google import genai
        from google.genai import types

        self.s = settings
        self.types = types
        key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (put it in .env)")
        self.model = settings.gemini_model
        self.client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                timeout=int(settings.llm_timeout_s * 1000),  # milliseconds
                retry_options=types.HttpRetryOptions(
                    attempts=settings.llm_max_retries + 1, http_status_codes=[429, 500, 502, 503, 504]
                ),
            ),
        )

    def _config(self, system: str, max_tokens: int, schema: type[BaseModel] | None = None):
        kw: dict[str, Any] = {"system_instruction": system, "max_output_tokens": max_tokens}
        if schema is not None:
            kw["response_mime_type"] = "application/json"
            kw["response_schema"] = schema
        return self.types.GenerateContentConfig(**kw)

    @staticmethod
    def _contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            content = m["content"]
            if not isinstance(content, str):  # flatten structured blocks to text
                content = "\n\n".join(b.get("text") or b.get("source", {}).get("data", "") for b in content)
            out.append({"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": content}]})
        return out

    async def aparse(self, *, system: str, prompt: str, schema: type[T], max_tokens: int = 4000) -> T:
        resp = await self.client.aio.models.generate_content(
            model=self.model, contents=prompt, config=self._config(system, max_tokens, schema)
        )
        _usage(resp.usage_metadata)
        _check_blocked(resp)
        if isinstance(resp.parsed, schema):
            return resp.parsed
        raw = _text(resp)
        if not raw:
            raise ValueError(f"Structured output missing (finish_reason={_finish_name(resp)})")
        return schema.model_validate(json.loads(raw))

    def complete(self, *, system: str, prompt: str, max_tokens: int = 1000) -> str:
        resp = self.client.models.generate_content(
            model=self.model, contents=prompt, config=self._config(system, max_tokens)
        )
        _usage(resp.usage_metadata)
        _check_blocked(resp)
        return _text(resp).strip()

    async def stream_answer(self, *, system: str, messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        stream = await self.client.aio.models.generate_content_stream(
            model=self.model, contents=self._contents(messages), config=self._config(system, self.s.llm_max_tokens)
        )
        last = None
        async for chunk in stream:
            last = chunk
            _check_blocked(chunk)
            text = _text(chunk)
            if text:
                yield {"type": "text", "text": text}
        usage = _usage(getattr(last, "usage_metadata", None))
        finish = (_finish_name(last) or "STOP").lower() if last is not None else "stop"
        yield {"type": "done", "stop_reason": finish, "usage": usage, "model": self.model}
