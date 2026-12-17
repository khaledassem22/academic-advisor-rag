"""Tests for token-aware recursive chunking and token estimation."""

from rag.chunker import TokenAwareRecursiveSplitter, chunk_pages
from rag.pdf_extractor import ExtractedPage
from rag.token_utils import enforce_token_budget, estimate_tokens


def test_estimate_tokens_arabic_english_mixed():
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0
    en_tokens = estimate_tokens("What are the prerequisites for Machine Learning?")
    ar_tokens = estimate_tokens("ما هي متطلبات دخول مادة Deep Learning؟")
    assert en_tokens >= 6
    assert ar_tokens >= 6


def test_recursive_splitter_respects_token_size_and_overlap():
    paragraph = (
        "المادة: Deep Learning (AI424) - الساعات المعتمدة: 3 ساعات - المتطلب السابق: AI216.\n"
    )
    long_text = "\n\n".join(f"Section {i}: {paragraph * 5}" for i in range(1, 10))
    splitter = TokenAwareRecursiveSplitter(chunk_size_tokens=550, chunk_overlap_tokens=90)
    chunks = splitter.split_text(long_text)

    assert len(chunks) >= 2
    for ch in chunks:
        assert estimate_tokens(ch) <= 550


def test_chunk_pages_preserves_page_numbers():
    pages = [
        ExtractedPage(page_number=15, text="شروط التسجيل والحد الأقصى للساعات المعتمدة 18 ساعة."),
        ExtractedPage(page_number=56, text="AI424 Deep Learning Credit Hours: 3 Pre-Requisites: AI216"),
    ]
    chunks = chunk_pages(pages, document_name="Student Guide.pdf", chunk_size_tokens=600, chunk_overlap_tokens=90)
    assert len(chunks) == 2
    assert chunks[0].page_number == 15
    assert chunks[0].chunk_index == 0
    assert chunks[1].page_number == 56
    assert chunks[1].chunk_index == 1
    assert chunks[1].metadata["document_name"] == "Student Guide.pdf"


def test_enforce_token_budget():
    items = [
        {"content": "Short first chunk about AI424 Deep Learning prerequisites AI216."},
        {"content": " ".join(["extra"] * 200)},
    ]
    trimmed = enforce_token_budget(items, max_tokens=40)
    assert len(trimmed) == 1
    assert estimate_tokens(trimmed[0]["content"]) <= 40
