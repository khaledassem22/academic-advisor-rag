"""End-to-end tests for ingestion, deduplication, department filtering, and retrieval."""

from pathlib import Path

import pymupdf

from rag.config import RAGConfig, get_config
from rag.ingestion import get_document_stats, ingest_pdf
from rag.retriever import retrieve_context
from rag.token_utils import estimate_tokens
from rag.vector_store import SQLiteVectorStore

STUDENT_GUIDE_PDF = Path(__file__).resolve().parent.parent / "data" / "pdfs" / "Student Guide.pdf"


def _make_config(tmp_path: Path) -> RAGConfig:
    base = get_config()
    return RAGConfig(
        pdf_dir=base.pdf_dir,
        chunk_size_tokens=base.chunk_size_tokens,
        chunk_overlap_tokens=base.chunk_overlap_tokens,
        embedding_model_name=base.embedding_model_name,
        embedding_backend=base.embedding_backend,
        embedding_dimension=base.embedding_dimension,
        vector_store_backend="sqlite",
        sqlite_db_path=tmp_path / "test_rag.db",
        database_url=None,
        top_k=3,
        similarity_threshold=0.25,
        max_context_tokens=1800,
        enable_ocr=base.enable_ocr,
        ocr_min_text_chars=base.ocr_min_text_chars,
        ocr_dpi=base.ocr_dpi,
    )


def _create_simple_pdf(path: Path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for txt in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), txt, fontsize=12)
    doc.save(str(path))
    doc.close()


def test_duplicate_prevention_and_modified_pdf_detection(tmp_path: Path):
    cfg = _make_config(tmp_path)
    store = SQLiteVectorStore(cfg.sqlite_db_path)

    pdf_path = tmp_path / "ai_rules.pdf"
    _create_simple_pdf(pdf_path, ["Artificial Intelligence Department prerequisite rule: complete AI216 before AI424."])

    first = ingest_pdf(pdf_path, department_id="AI", config=cfg, vector_store=store)
    assert first.status == "ingested"
    assert first.chunks_stored == 1

    # Re-ingesting unchanged PDF must skip without duplicating chunks
    second = ingest_pdf(pdf_path, department_id="AI", config=cfg, vector_store=store)
    assert second.status == "skipped_unchanged"
    assert get_document_stats(config=cfg, vector_store=store)["chunks"] == 1

    # Modifying the PDF triggers reprocessing and replaces old chunks
    _create_simple_pdf(pdf_path, ["Updated AI Department rule: complete AI314 and AI216 before graduation."])
    third = ingest_pdf(pdf_path, department_id="AI", config=cfg, vector_store=store)
    assert third.status == "reprocessed"
    assert get_document_stats(config=cfg, vector_store=store)["chunks"] == 1

    hits = retrieve_context("AI314 graduation rule", department_id="AI", top_k=2, config=cfg, vector_store=store)
    assert len(hits) == 1
    assert "AI314" in hits[0]["content"]


def test_department_filtering_and_shared_documents(tmp_path: Path):
    cfg = _make_config(tmp_path)
    store = SQLiteVectorStore(cfg.sqlite_db_path)

    shared_pdf = tmp_path / "college_regulations.pdf"
    ai_pdf = tmp_path / "ai_only.pdf"
    cs_pdf = tmp_path / "cs_only.pdf"

    _create_simple_pdf(shared_pdf, ["Shared college regulation: minimum CGPA for graduation is 2.00 across all departments."])
    _create_simple_pdf(ai_pdf, ["Exclusive AI Department track: Deep Learning AI424 and Computational Neuroscience AI323."])
    _create_simple_pdf(cs_pdf, ["Exclusive CS Department track: Compiler Construction CS401 and Operating Systems CS302."])

    ingest_pdf(shared_pdf, department_id=None, config=cfg, vector_store=store)
    ingest_pdf(ai_pdf, department_id="AI", config=cfg, vector_store=store)
    ingest_pdf(cs_pdf, department_id="CS", config=cfg, vector_store=store)

    ai_hits = retrieve_context("Compiler Construction CS401 Deep Learning", department_id="AI", top_k=5, similarity_threshold=0.0, config=cfg, vector_store=store)
    ai_docs = {h["document_name"] for h in ai_hits}
    assert "ai_only.pdf" in ai_docs
    assert "college_regulations.pdf" in ai_docs
    assert "cs_only.pdf" not in ai_docs

    cs_hits = retrieve_context("Deep Learning AI424 Compiler Construction", department_id="CS", top_k=5, similarity_threshold=0.0, config=cfg, vector_store=store)
    cs_docs = {h["document_name"] for h in cs_hits}
    assert "cs_only.pdf" in cs_docs
    assert "college_regulations.pdf" in cs_docs
    assert "ai_only.pdf" not in cs_docs

    # Integer department IDs (1 -> AI, 2 -> CS) must behave identically to string IDs
    ai_int_hits = retrieve_context("Deep Learning AI424", department_id=1, top_k=5, similarity_threshold=0.0, config=cfg, vector_store=store)
    ai_int_docs = {h["document_name"] for h in ai_int_hits}
    assert "ai_only.pdf" in ai_int_docs
    assert "college_regulations.pdf" in ai_int_docs
    assert "cs_only.pdf" not in ai_int_docs

    cs_int_hits = retrieve_context("Compiler Construction CS401", department_id=2, top_k=5, similarity_threshold=0.0, config=cfg, vector_store=store)
    cs_int_docs = {h["document_name"] for h in cs_int_hits}
    assert "cs_only.pdf" in cs_int_docs
    assert "college_regulations.pdf" in cs_int_docs
    assert "ai_only.pdf" not in cs_int_docs


def test_real_student_guide_queries_and_token_budget(tmp_path: Path):
    cfg = _make_config(tmp_path)
    store = SQLiteVectorStore(cfg.sqlite_db_path)

    res = ingest_pdf(STUDENT_GUIDE_PDF, department_id=None, config=cfg, vector_store=store)
    assert res.status == "ingested"
    assert res.pages_extracted >= 60
    assert res.chunks_stored >= res.pages_extracted

    # 1. Deep Learning prerequisites (Arabic + English term)
    dl_hits = retrieve_context(
        "ما هي متطلبات دخول مادة Deep Learning؟",
        department_id="AI",
        top_k=3,
        config=cfg,
        vector_store=store,
    )
    assert len(dl_hits) >= 1
    assert any("Deep Learning" in h["content"] and "AI216" in h["content"] for h in dl_hits)
    assert any(h["page_number"] in {56, 62} for h in dl_hits)

    # 2. Level 3 courses (Arabic)
    lvl3_hits = retrieve_context(
        "ما هي مواد المستوى الثالث؟",
        department_id="AI",
        top_k=3,
        config=cfg,
        vector_store=store,
    )
    assert len(lvl3_hits) >= 1
    assert any("المستوى الثالث" in h["content"] for h in lvl3_hits)

    # 3. Machine Learning prerequisites (English)
    ml_hits = retrieve_context(
        "What are the prerequisites for Machine Learning?",
        department_id="AI",
        top_k=3,
        config=cfg,
        vector_store=store,
    )
    assert len(ml_hits) >= 1
    assert any("Machine" in h["content"] and "AI127" in h["content"] for h in ml_hits)
    assert any(h["page_number"] == 49 for h in ml_hits)

    # 4. Credit hours (Arabic)
    cr_hits = retrieve_context(
        "كم عدد الساعات المعتمدة لهذه المادة؟",
        department_id="CS",
        top_k=3,
        config=cfg,
        vector_store=store,
    )
    assert len(cr_hits) >= 1

    # 5. Output schema and token budget enforcement
    budget_hits = retrieve_context(
        "ما هي متطلبات التخرج والساعات المعتمدة؟",
        department_id="CS",
        top_k=5,
        max_tokens=300,
        config=cfg,
        vector_store=store,
    )
    assert len(budget_hits) >= 1
    total_tokens = sum(estimate_tokens(h["content"]) for h in budget_hits)
    assert total_tokens <= 300
    for item in budget_hits:
        assert set(item.keys()) == {"content", "document_name", "page_number", "chunk_index", "similarity_score"}
        assert item["document_name"] == "Student Guide.pdf"
        assert isinstance(item["page_number"], int) and item["page_number"] >= 1
        assert isinstance(item["similarity_score"], float)
