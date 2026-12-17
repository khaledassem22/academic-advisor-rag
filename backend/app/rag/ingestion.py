"""PDF -> chunks -> embeddings -> document_chunks.   >>> OWNER: RAG teammate <<<

Baseline implementation (page-aware fixed-size chunking). Improve freely:
better splitting (headings / tables), OCR for scanned PDFs, metadata, etc.
Contract: ingest_document(db, document) must leave `document_chunks` filled
(page_number is 1-based) and raise an Exception with a readable message on failure.
"""
from pypdf import PdfReader
from sqlalchemy import delete
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Document, DocumentChunk
from .embeddings import embed_texts


def extract_pages(path: str) -> list[tuple[int, str]]:
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").replace("\x00", "").strip()
        if text:
            pages.append((i, text))
    return pages


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = " ".join(text.split())
    if len(text) <= size:
        return [text] if text else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # prefer cutting on whitespace
            cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut != -1 else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def ingest_document(db: Session, document: Document) -> int:
    s = get_settings()
    items: list[tuple[int, str]] = []
    for page_no, text in extract_pages(document.file_path):
        items.extend((page_no, c) for c in chunk_text(text, s.chunk_size, s.chunk_overlap))
    if not items:
        raise ValueError("No extractable text found (scanned PDF? OCR is required).")

    vectors = embed_texts([t for _, t in items])
    db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
    db.add_all(
        DocumentChunk(document_id=document.id, content=text, embedding=vec, page_number=page_no, chunk_index=i)
        for i, ((page_no, text), vec) in enumerate(zip(items, vectors))
    )
    db.flush()
    return len(items)
