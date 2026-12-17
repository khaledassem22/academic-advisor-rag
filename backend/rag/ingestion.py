"""Document ingestion pipeline with hash-based deduplication and change detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .chunker import chunk_pages
from .config import RAGConfig, get_config
from .document_loader import discover_pdfs, load_pdf_metadata
from .embeddings import embed_texts
from .pdf_extractor import extract_pdf_pages
from .vector_store import BaseVectorStore, get_vector_store


@dataclass(frozen=True)
class IngestionResult:
    """Summary of ingesting a single PDF file."""

    document_name: str
    file_path: str
    department_id: Optional[str]
    status: str  # "ingested", "reprocessed", "skipped_unchanged", "skipped_empty"
    pages_extracted: int
    chunks_stored: int
    document_id: Optional[str] = None


def ingest_pdf(
    file_path: str | Path,
    department_id: Optional[Union[int, str]] = None,
    *,
    config: Optional[RAGConfig] = None,
    vector_store: Optional[BaseVectorStore] = None,
    force: bool = False,
) -> IngestionResult:
    """Process a single PDF and store its chunks and embeddings.

    Skips processing if the PDF has already been ingested with the same SHA-256
    file hash and department_id (unless `force=True`). Automatically deletes old
    chunks and reprocesses when the file content changes.
    """
    cfg = config or get_config()
    store = vector_store or get_vector_store(cfg)

    doc_meta = load_pdf_metadata(file_path, department_id=department_id)
    str_path = str(doc_meta.file_path)

    existing = store.get_document_by_path(str_path)
    if (
        not force
        and existing is not None
        and existing.file_hash == doc_meta.file_hash
        and existing.department_id == doc_meta.department_id
    ):
        return IngestionResult(
            document_name=doc_meta.document_name,
            file_path=str_path,
            department_id=doc_meta.department_id,
            status="skipped_unchanged",
            pages_extracted=0,
            chunks_stored=0,
            document_id=existing.id,
        )

    pages = extract_pdf_pages(doc_meta.file_path, config=cfg)
    if not pages:
        return IngestionResult(
            document_name=doc_meta.document_name,
            file_path=str_path,
            department_id=doc_meta.department_id,
            status="skipped_empty",
            pages_extracted=0,
            chunks_stored=0,
            document_id=existing.id if existing else None,
        )

    chunks = chunk_pages(pages, document_name=doc_meta.document_name, config=cfg)
    if not chunks:
        return IngestionResult(
            document_name=doc_meta.document_name,
            file_path=str_path,
            department_id=doc_meta.department_id,
            status="skipped_empty",
            pages_extracted=len(pages),
            chunks_stored=0,
            document_id=existing.id if existing else None,
        )

    embeddings = embed_texts([c.content for c in chunks], config=cfg)
    doc_id = store.upsert_document_chunks(
        document_name=doc_meta.document_name,
        file_path=str_path,
        file_hash=doc_meta.file_hash,
        department_id=doc_meta.department_id,
        chunks=chunks,
        embeddings=embeddings,
    )

    return IngestionResult(
        document_name=doc_meta.document_name,
        file_path=str_path,
        department_id=doc_meta.department_id,
        status="reprocessed" if existing is not None else "ingested",
        pages_extracted=len(pages),
        chunks_stored=len(chunks),
        document_id=doc_id,
    )


def ingest_directory(
    directory_path: Optional[str | Path] = None,
    *,
    config: Optional[RAGConfig] = None,
    vector_store: Optional[BaseVectorStore] = None,
    force: bool = False,
) -> List[IngestionResult]:
    """Process all supported PDF files in `directory_path` (defaults to `config.pdf_dir`).

    Top-level PDFs are ingested as shared (`department_id=None`). PDFs placed inside
    department subdirectories (e.g., `AI/`, `CS/`) inherit that department automatically.
    """
    cfg = config or get_config()
    store = vector_store or get_vector_store(cfg)
    target_dir = Path(directory_path) if directory_path is not None else cfg.pdf_dir

    discovered = discover_pdfs(target_dir)
    results: List[IngestionResult] = []
    for doc in discovered:
        res = ingest_pdf(
            doc.file_path,
            department_id=doc.department_id,
            config=cfg,
            vector_store=store,
            force=force,
        )
        results.append(res)
    return results


def get_document_stats(
    config: Optional[RAGConfig] = None,
    vector_store: Optional[BaseVectorStore] = None,
) -> Dict[str, Any]:
    """Return the number of processed documents and stored chunks."""
    cfg = config or get_config()
    store = vector_store or get_vector_store(cfg)
    return store.get_stats()
