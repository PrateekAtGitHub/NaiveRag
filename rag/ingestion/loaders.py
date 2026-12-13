"""Document loaders: turn raw bytes into structured ``Section`` lists.

Each loader keeps structure (pages, headings, tables) because downstream
chunking and citations depend on it. Register new formats with ``@register``.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import mimetypes
import re
from pathlib import Path
from typing import Callable

from rag.models import Section

log = logging.getLogger(__name__)

Loader = Callable[[bytes, str], tuple[str | None, list[Section]]]
_LOADERS: dict[str, Loader] = {}


def register(*exts: str):
    def deco(fn: Loader) -> Loader:
        for e in exts:
            _LOADERS[e.lower()] = fn
        return fn

    return deco


def supported_extensions() -> set[str]:
    return set(_LOADERS)


class UnsupportedFormat(Exception):
    pass


def load_bytes(data: bytes, filename: str) -> tuple[str, str, list[Section]]:
    """Returns (title, mime_type, sections)."""
    ext = Path(filename).suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise UnsupportedFormat(f"No loader for '{ext}' ({filename})")
    title, sections = loader(data, filename)
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return title or Path(filename).stem.replace("_", " ").replace("-", " ").title(), mime, sections


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- plain text
@register(".txt", ".text", ".log", ".rst")
def load_text(data: bytes, filename: str):
    return None, [Section(text=_decode(data))]


# ---------------------------------------------------------------- markdown
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@register(".md", ".markdown")
def load_markdown(data: bytes, filename: str):
    text = _decode(data)
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    title = None
    in_code = False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(text=body, heading_path=[h for _, h in stack]))
        buf.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _MD_HEADING.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            if title is None and level == 1:
                title = heading
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            continue
        buf.append(line)
    flush()
    return title, sections


# ---------------------------------------------------------------- HTML
@register(".html", ".htm")
def load_html(data: bytes, filename: str):
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(_decode(data), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "form"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else None
    sections: list[Section] = []
    path: list[str] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(text=body, heading_path=list(path)))
        buf.clear()

    body = soup.body or soup
    for el in body.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "table", "blockquote"]):
        if el.find_parent(["table", "li", "pre"]) is not None and el.name != "table":
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            flush()
            level = int(el.name[1])
            path[:] = path[: level - 1] + [el.get_text(" ", strip=True)]
        elif el.name == "table":
            rows = [
                " | ".join(c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"]))
                for tr in el.find_all("tr")
            ]
            flush()
            sections.append(Section(text="\n".join(rows), heading_path=list(path), kind="table"))
        else:
            t = el.get_text(" ", strip=True)
            if t:
                buf.append(("- " if el.name == "li" else "") + t)
    flush()
    return title, sections


# ---------------------------------------------------------------- PDF
@register(".pdf")
def load_pdf(data: bytes, filename: str):
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as e:
            raise UnsupportedFormat(f"Encrypted PDF: {filename}") from e
    title = None
    try:
        if reader.metadata and reader.metadata.title:
            title = str(reader.metadata.title)
    except Exception:
        pass
    sections = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            sections.append(Section(text=text, page=i))
    if not sections:
        # Scanned PDF: plug OCR (e.g. Tesseract / Textract) in here.
        log.warning("PDF has no extractable text (scanned?): %s", filename)
    return title, sections


# ---------------------------------------------------------------- DOCX
@register(".docx")
def load_docx(data: bytes, filename: str):
    import docx

    d = docx.Document(io.BytesIO(data))
    title = d.core_properties.title or None
    sections: list[Section] = []
    path: list[str] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(text=body, heading_path=list(path)))
        buf.clear()

    for p in d.paragraphs:
        style = (p.style.name or "").lower() if p.style is not None else ""
        if style.startswith("heading"):
            flush()
            try:
                level = int(style.split()[-1])
            except ValueError:
                level = 1
            path[:] = path[: level - 1] + [p.text.strip()]
        elif style == "title" and not title:
            title = p.text.strip()
        elif p.text.strip():
            buf.append(p.text)
    flush()
    for table in d.tables:
        rows = [" | ".join(c.text.strip() for c in row.cells) for row in table.rows]
        sections.append(Section(text="\n".join(rows), kind="table"))
    return title, sections


# ---------------------------------------------------------------- CSV / JSON
@register(".csv", ".tsv")
def load_csv(data: bytes, filename: str, rows_per_section: int = 50):
    text = _decode(data)
    delim = "\t" if filename.lower().endswith(".tsv") else ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    if not rows:
        return None, []
    header, body = rows[0], rows[1:]
    sections = []
    for i in range(0, len(body), rows_per_section):
        lines = [
            "; ".join(f"{h}: {v}" for h, v in zip(header, r) if v.strip())
            for r in body[i : i + rows_per_section]
        ]
        sections.append(Section(text="\n".join(lines), kind="table"))
    return None, sections


@register(".json", ".jsonl")
def load_json(data: bytes, filename: str):
    text = _decode(data)
    if filename.lower().endswith(".jsonl"):
        items = [json.loads(l) for l in text.splitlines() if l.strip()]
    else:
        obj = json.loads(text)
        items = obj if isinstance(obj, list) else [obj]
    return None, [Section(text=json.dumps(it, ensure_ascii=False, indent=1)) for it in items]
