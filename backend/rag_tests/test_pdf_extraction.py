"""Tests for PDF text extraction, Arabic/English handling, table OCR, and text cleaning."""

from pathlib import Path

from rag.config import get_config
from rag.pdf_extractor import extract_pdf_pages
from rag.text_cleaner import clean_pdf_text

STUDENT_GUIDE_PDF = Path(__file__).resolve().parent.parent / "data" / "pdfs" / "Student Guide.pdf"


def test_text_cleaner_normalizes_arabic_and_artifacts():
    dirty = "الفصل\u0640\u0640 الدراس ي\u200f الأول\n\n\n47\n"
    cleaned = clean_pdf_text(dirty, page_number=47)
    assert "\u0640" not in cleaned
    assert "\u200f" not in cleaned
    assert "الدراسي" in cleaned
    assert cleaned.strip() == "الفصل الدراسي الأول"


def test_extract_student_guide_arabic_english_and_tables():
    assert STUDENT_GUIDE_PDF.exists(), f"Missing PDF at {STUDENT_GUIDE_PDF}"
    cfg = get_config()
    pages = extract_pdf_pages(STUDENT_GUIDE_PDF, config=cfg)

    by_page = {p.page_number: p for p in pages}
    assert len(pages) >= 60

    # Arabic prose page preservation
    assert 2 in by_page
    assert "عزيزي الطالب" in by_page[2].text

    # Credit hours & regulations (Arabic + numbers)
    assert 30 in by_page
    assert "138" in by_page[30].text

    # Mixed Arabic + English native table (Levels table)
    assert 33 in by_page
    assert "Freshman" in by_page[33].text
    assert "Junior" in by_page[33].text

    # Image-based study plan tables recovered via OCR with exact page numbers
    assert 49 in by_page
    assert "Machine" in by_page[49].text
    assert "AI127" in by_page[49].text

    assert 53 in by_page
    assert "المستوى الثالث" in by_page[53].text
    assert "CSC313" in by_page[53].text

    assert 56 in by_page
    assert "Deep Learning" in by_page[56].text
    assert "AI216" in by_page[56].text
