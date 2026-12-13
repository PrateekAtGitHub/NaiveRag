"""LLM interface used by the pipelines, plus the factory.

The only provider is Google Gemini (``rag.generation.gemini``). To add another,
subclass ``BaseLLM`` and return it from ``build_llm``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, TypeVar

from pydantic import BaseModel

from rag.config import Settings

T = TypeVar("T", bound=BaseModel)


class LLMRefusal(Exception):
    def __init__(self, category: str | None, explanation: str | None):
        super().__init__(f"Model declined the request (category={category})")
        self.category = category
        self.explanation = explanation


class BaseLLM(ABC):
    """What the pipelines need from a model provider."""

    @abstractmethod
    async def aparse(self, *, system: str, prompt: str, schema: type[T], max_tokens: int = 4000) -> T:
        """Structured output validated against a Pydantic schema."""

    @abstractmethod
    def complete(self, *, system: str, prompt: str, max_tokens: int = 1000) -> str:
        """Short synchronous completion (offline ingestion)."""

    @abstractmethod
    def stream_answer(self, *, system: str, messages: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        """Yields {"type": "text", "text"} events, then {"type": "done", "stop_reason", "usage", "model"}."""


def build_llm(settings: Settings) -> BaseLLM:
    from rag.generation.gemini import GeminiLLM

    return GeminiLLM(settings)
