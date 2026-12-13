"""Text normalisation, boilerplate removal, PII redaction and near-duplicate detection."""
from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter

from rag.models import Section

_WS = re.compile(r"[ \t ]+")
_MANY_NL = re.compile(r"\n{3,}")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _CTRL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)          # re-join words hyphenated across lines
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _MANY_NL.sub("\n\n", text)
    return text.strip()


def strip_repeated_lines(sections: list[Section], min_pages: int = 3, ratio: float = 0.6) -> list[Section]:
    """Remove page headers/footers: short lines repeated on most pages (PDFs)."""
    paged = [s for s in sections if s.page is not None]
    if len(paged) < min_pages:
        return sections
    counts: Counter[str] = Counter()
    for s in paged:
        counts.update({l for l in s.text.splitlines() if 0 < len(l) < 80})
    threshold = max(2, int(len(paged) * ratio))
    boiler = {l for l, c in counts.items() if c >= threshold}
    if not boiler:
        return sections
    out = []
    for s in sections:
        kept = "\n".join(l for l in s.text.splitlines() if l not in boiler)
        out.append(s.model_copy(update={"text": kept}))
    return out


# ---- PII redaction -----------------------------------------------------------
# Regex redaction is a baseline. For regulated workloads, swap in Microsoft
# Presidio / AWS Comprehend in ``redact_pii``; the call site stays the same.
_PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})[ .-]?\d{3,4}[ .-]?\d{3,4}(?!\w)")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("API_KEY", re.compile(r"\b(?:sk|pk|api|key)[-_][A-Za-z0-9_-]{16,}\b", re.I)),
]


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    found: dict[str, int] = {}
    for label, pat in _PII_PATTERNS:
        text, n = pat.subn(f"[{label}]", text)
        if n:
            found[label] = found.get(label, 0) + n
    return text, found


# ---- near-duplicate detection (MinHash-free shingle Jaccard) ------------------
def shingles(text: str, k: int = 5) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return {zlib.crc32(" ".join(words).encode())}
    return {zlib.crc32(" ".join(words[i : i + k]).encode()) for i in range(len(words) - k + 1)}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
