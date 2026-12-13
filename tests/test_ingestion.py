from rag.ingestion.chunking import ChunkerConfig, chunk_document
from rag.ingestion.cleaning import normalize, redact_pii
from rag.ingestion.loaders import load_bytes
from rag.ingestion.pipeline import SourceItem, doc_id_for
from rag.models import Document, Section
from rag.tokens import count_tokens

from .conftest import SAMPLES


def test_markdown_loader_keeps_heading_path():
    title, _, sections = load_bytes((SAMPLES / "hr" / "leave_policy.md").read_bytes(), "leave_policy.md")
    assert title == "Employee Leave Policy"
    assert any(s.heading_path[-1] == "Sick Leave" for s in sections)


def test_html_loader_strips_boilerplate_and_keeps_tables():
    title, _, sections = load_bytes((SAMPLES / "finance" / "expense_policy.html").read_bytes(), "x.html")
    text = "\n".join(s.text for s in sections)
    assert title == "Travel and Expense Policy"
    assert "Copyright" not in text and "Home | Finance" not in text
    assert any(s.kind == "table" and "USD 250" in s.text for s in sections)


def test_csv_loader_emits_key_value_rows():
    _, _, sections = load_bytes((SAMPLES / "finance" / "q3_budget.csv").read_bytes(), "q3.csv")
    assert "department: Marketing; q3_budget_usd: 450000" in sections[0].text


def test_normalize_and_pii():
    assert normalize("hyphen-\nated   words\n\n\n\nend") == "hyphenated words\n\nend"
    red, found = redact_pii("mail a.b@corp.com or call +1 415-555-0100, SSN 123-45-6789")
    assert "[EMAIL]" in red and "[SSN]" in red and found["EMAIL"] == 1


def test_chunks_respect_token_budget_and_carry_metadata():
    body = "\n\n".join(f"Paragraph {i}. " + "The policy states many important things. " * 3 for i in range(120))
    doc = Document(doc_id="d1", source="s", title="Big Doc", mime_type="text/plain",
                   sections=[Section(text=body, heading_path=["Intro"])], content_hash="h")
    chunks = chunk_document(doc, ChunkerConfig(chunk_size=200, chunk_overlap=30))
    assert len(chunks) > 5
    assert all(count_tokens(c.text) <= 200 for c in chunks)
    assert all(c.metadata["section"] == "Intro" and c.embed_text.startswith("Document: Big Doc") for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    # overlap: consecutive chunks share text
    assert chunks[1].text.split("\n")[0].strip() in chunks[0].text


def test_incremental_update_and_prune(pipeline, index):
    items = list(pipeline.iter_directory(SAMPLES))
    r1 = pipeline.run(items)
    assert r1.added == 6 and r1.failed == 0
    n_chunks = index.vectors.count()

    r2 = pipeline.run(items)
    assert r2.skipped_unchanged == 6 and r2.added == 0
    assert index.vectors.count() == n_chunks

    changed = items[0]
    changed.data = changed.data + b"\n\nNew paragraph about quarterly planning offsites in Lisbon."
    r3 = pipeline.run(items)
    assert r3.updated == 1
    assert index.vectors.count() >= n_chunks

    r4 = pipeline.run(items[1:], prune_missing_for="default")
    assert r4.deleted == 1
    gone = doc_id_for("default", changed.source)
    assert index.registry.get_document(gone) is None
    assert all(c.doc_id != gone for c in index.vectors.all_chunks())


def test_exact_duplicate_content_is_skipped(pipeline):
    data = (SAMPLES / "hr" / "remote_work.md").read_bytes()
    rep = pipeline.run([SourceItem(source="a", data=data, filename="a.md"),
                        SourceItem(source="b", data=data, filename="b.md")])
    assert rep.added == 1 and rep.skipped_duplicate == 1


def test_bad_file_is_isolated(pipeline):
    rep = pipeline.run([SourceItem(source="bad", data=b"%PDF-garbage", filename="bad.pdf"),
                        SourceItem(source="ok", data=b"# T\n\nSome valid text " * 10, filename="ok.md")])
    assert rep.failed == 1 and rep.added == 1 and rep.errors[0]["source"] == "bad"


def test_index_persists_and_reloads(loaded_index, settings):
    from rag.embeddings import HashEmbedder
    from rag.index import Index

    fresh = Index(settings, embedder=HashEmbedder(settings.embedding_dim))
    assert fresh.vectors.count() == loaded_index.vectors.count() > 0
    assert fresh.bm25.search("E-4012", 1)
