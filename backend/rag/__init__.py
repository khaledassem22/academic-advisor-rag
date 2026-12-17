"""Public integration interface for the Academic Advisor RAG pipeline."""

from .config import RAGConfig, get_config
from .ingestion import IngestionResult, get_document_stats, ingest_directory, ingest_pdf
from .retriever import retrieve_context
from .token_utils import estimate_tokens

__all__ = [
    "RAGConfig",
    "IngestionResult",
    "get_config",
    "ingest_pdf",
    "ingest_directory",
    "retrieve_context",
    "estimate_tokens",
    "get_document_stats",
]
