"""Configuration management for the Academic Advisor RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables from .env if present (without overriding existing env vars)
load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(raw: Optional[str], default_rel: str) -> Path:
    if not raw:
        return (PROJECT_ROOT / default_rel).resolve()
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@dataclass(frozen=True)
class RAGConfig:
    """Immutable configuration settings for PDF ingestion, embeddings, storage, and retrieval."""

    pdf_dir: Path
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    embedding_model_name: str
    embedding_backend: str
    embedding_dimension: int
    vector_store_backend: str
    sqlite_db_path: Path
    database_url: Optional[str]
    top_k: int
    similarity_threshold: float
    max_context_tokens: int
    enable_ocr: bool
    ocr_min_text_chars: int
    ocr_dpi: int
    db_pool_min_size: int = 1
    db_pool_max_size: int = 5
    db_connect_timeout: int = 10

    def validate(self) -> None:
        if not 50 <= self.chunk_size_tokens <= 4000:
            raise ValueError(f"chunk_size_tokens must be between 50 and 4000, got {self.chunk_size_tokens}")
        if not 0 <= self.chunk_overlap_tokens < self.chunk_size_tokens:
            raise ValueError(
                f"chunk_overlap_tokens ({self.chunk_overlap_tokens}) must be >= 0 and < chunk_size_tokens ({self.chunk_size_tokens})"
            )
        if self.db_pool_min_size < 1 or self.db_pool_max_size < self.db_pool_min_size:
            raise ValueError(
                f"Invalid DB pool sizes: min={self.db_pool_min_size}, max={self.db_pool_max_size}"
            )
        if self.db_connect_timeout < 1:
            raise ValueError(f"db_connect_timeout must be >= 1, got {self.db_connect_timeout}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError(f"similarity_threshold must be between 0.0 and 1.0, got {self.similarity_threshold}")
        if self.max_context_tokens < 1:
            raise ValueError(f"max_context_tokens must be >= 1, got {self.max_context_tokens}")


def _normalize_store_backend(raw: str) -> str:
    val = raw.strip().lower()
    if val in {"supabase", "pgvector", "postgres", "postgresql"}:
        return "supabase"
    if val == "sqlite":
        return "sqlite"
    return val


def get_config() -> RAGConfig:
    """Build and validate a RAGConfig from environment variables with sensible defaults."""
    database_url = os.getenv("DATABASE_URL") or None
    raw_backend = os.getenv("RAG_VECTOR_STORE") or os.getenv("VECTOR_STORE_BACKEND")
    if raw_backend:
        resolved_backend = _normalize_store_backend(raw_backend)
    else:
        resolved_backend = "supabase" if database_url else "sqlite"

    config = RAGConfig(
        pdf_dir=_resolve_path(os.getenv("DATA_PDF_DIR"), "data/pdfs"),
        chunk_size_tokens=int(os.getenv("CHUNK_SIZE_TOKENS", "600")),
        chunk_overlap_tokens=int(os.getenv("CHUNK_OVERLAP_TOKENS", "90")),
        embedding_model_name=os.getenv(
            "EMBEDDING_MODEL_NAME",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "auto"),
        embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "384")),
        vector_store_backend=resolved_backend,
        sqlite_db_path=_resolve_path(os.getenv("SQLITE_DB_PATH"), "data/rag_store.db"),
        database_url=database_url,
        db_pool_min_size=int(os.getenv("DB_POOL_MIN_SIZE", "1")),
        db_pool_max_size=int(os.getenv("DB_POOL_MAX_SIZE", "5")),
        db_connect_timeout=int(os.getenv("DB_CONNECT_TIMEOUT", "10")),
        top_k=int(os.getenv("DEFAULT_TOP_K", "3")),
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.35")),
        max_context_tokens=int(os.getenv("MAX_CONTEXT_TOKENS", "1800")),
        enable_ocr=_parse_bool(os.getenv("ENABLE_OCR"), True),
        ocr_min_text_chars=int(os.getenv("OCR_MIN_TEXT_CHARS", "200")),
        ocr_dpi=int(os.getenv("OCR_DPI", "220")),
    )
    config.validate()
    return config
