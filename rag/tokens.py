"""Token counting used for chunk sizing and context budgeting.

tiktoken's cl100k is not Gemini's tokenizer, but it is a fast, offline and
stable proxy (within ~10-20%), which is all chunk sizing needs. Budgets are set
conservatively to absorb the difference. If tiktoken's vocabulary can't be
downloaded (air-gapped hosts) we fall back to a word-based estimate.
"""
from __future__ import annotations

import re
from functools import lru_cache

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # pragma: no cover - offline environments
        return None


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return int(len(_WORD_RE.findall(text)) * 1.3) + 1


def truncate_tokens(text: str, max_tokens: int) -> str:
    enc = _encoder()
    if enc is not None:
        ids = enc.encode(text, disallowed_special=())
        return text if len(ids) <= max_tokens else enc.decode(ids[:max_tokens])
    words = text.split()
    return " ".join(words[: int(max_tokens / 1.3)])
