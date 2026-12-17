"""Vector search over pgvector.   >>> OWNER: RAG teammate (baseline works) <<<

Department rule: a student in AI sees documents of AI + documents with
department_id NULL ("Both"). Same for CS.
Ideas to improve: hybrid search (BM25 + vector), re-ranking, MMR, query rewriting.
"""
from dataclasses import dataclass, replace
from functools import lru_cache

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Department, Document, DocumentChunk
from .embeddings import embed_query


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    document_title: str
    page_number: int | None
    content: str
    score: float  # cosine similarity, higher = more relevant


def retrieve(db: Session, question: str, department_code: str | None, top_k: int | None = None) -> list[RetrievedChunk]:
    s = get_settings()
    if s.rag_engine == "shared":
        return _retrieve_shared(question, department_code)
    distance = DocumentChunk.embedding.cosine_distance(embed_query(question))
    stmt = (
        select(DocumentChunk, Document.title, distance.label("distance"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .outerjoin(Department, Department.id == Document.department_id)
        .where(Document.status == "ready")
        .order_by(distance)
        .limit(top_k or s.rag_top_k)
    )
    if department_code:
        stmt = stmt.where(or_(Document.department_id.is_(None), Department.code == department_code))

    results = []
    for chunk, title, dist in db.execute(stmt):
        score = 1.0 - float(dist)
        if score >= s.rag_min_score:
            results.append(RetrievedChunk(chunk.id, chunk.document_id, title, chunk.page_number, chunk.content, score))
    return results


@lru_cache
def _shared_store():
    """The team RAG package (Arabic normalisation + hybrid search) on the same database."""
    from rag import get_config
    from rag.vector_store import SupabaseVectorStore

    cfg = get_config()
    url = get_settings().database_url.replace("+psycopg2", "")
    cfg = replace(cfg, database_url=url, vector_store_backend="supabase")
    # ensure_schema=False: the web app never runs DDL on your database
    return cfg, SupabaseVectorStore(url, cfg.embedding_dimension, cfg.db_pool_min_size,
                                    cfg.db_pool_max_size, cfg.db_connect_timeout, ensure_schema=False)


def _retrieve_shared(question: str, department_code: str | None) -> list[RetrievedChunk]:
    from rag import retrieve_context

    cfg, store = _shared_store()
    hits = retrieve_context(question, department_code, top_k=cfg.top_k, config=cfg, vector_store=store)
    return [RetrievedChunk(0, None, h["document_name"], h["page_number"], h["content"], h["similarity_score"]) for h in hits]
