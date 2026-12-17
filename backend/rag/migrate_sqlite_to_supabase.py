"""Safe, idempotent migration of pre-computed chunks & embeddings from SQLite to Supabase pgvector."""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .chunker import DocumentChunk
from .config import RAGConfig, get_config
from .vector_store import SupabaseVectorStore


@dataclass(frozen=True)
class SQLiteInspection:
    """Pre-migration inspection report for the local SQLite RAG store."""

    sqlite_path: str
    documents: int
    chunks: int
    embedding_dimensions: List[int]
    duplicate_chunks: int


@dataclass(frozen=True)
class MigrationReport:
    """Summary of migrating SQLite records into Supabase PostgreSQL + pgvector."""

    documents_inspected: int
    chunks_inspected: int
    documents_migrated: int
    documents_skipped_unchanged: int
    chunks_migrated: int
    target_documents_total: int
    target_chunks_total: int
    verified: bool


def inspect_sqlite_store(sqlite_path: str | Path, expected_dimension: int = 384) -> SQLiteInspection:
    """Inspect SQLite documents, chunks, embedding dimensions, and duplicate chunk keys."""
    path = Path(sqlite_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunk_rows = conn.execute(
            "SELECT document_id, chunk_index, length(embedding) AS emb_bytes FROM document_chunks"
        ).fetchall()

        dims = sorted({int(r["emb_bytes"]) // 4 for r in chunk_rows})
        if dims and any(d != expected_dimension for d in dims):
            raise ValueError(
                f"Embedding dimension mismatch in SQLite store: found {dims}, expected [{expected_dimension}]"
            )

        seen_keys: set[tuple[str, int]] = set()
        duplicates = 0
        for r in chunk_rows:
            key = (str(r["document_id"]), int(r["chunk_index"]))
            if key in seen_keys:
                duplicates += 1
            seen_keys.add(key)

        return SQLiteInspection(
            sqlite_path=str(path),
            documents=doc_count,
            chunks=len(chunk_rows),
            embedding_dimensions=dims,
            duplicate_chunks=duplicates,
        )
    finally:
        conn.close()


def migrate_sqlite_to_supabase(
    sqlite_path: Optional[str | Path] = None,
    supabase_store: Optional[SupabaseVectorStore] = None,
    *,
    config: Optional[RAGConfig] = None,
    force: bool = False,
) -> MigrationReport:
    """Migrate existing documents and pre-computed embeddings from SQLite to Supabase pgvector.

    Does NOT regenerate embeddings and does NOT modify or delete the original SQLite database.
    Skips documents whose `file_hash` and `department_id` already match in Supabase unless `force=True`.
    """
    cfg = config or get_config()
    src_path = Path(sqlite_path).resolve() if sqlite_path is not None else cfg.sqlite_db_path
    inspection = inspect_sqlite_store(src_path, expected_dimension=cfg.embedding_dimension)
    if inspection.duplicate_chunks > 0:
        raise ValueError(
            f"SQLite store contains {inspection.duplicate_chunks} duplicate (document_id, chunk_index) records."
        )

    if supabase_store is None:
        if not cfg.database_url:
            raise ValueError("DATABASE_URL must be configured to migrate to Supabase.")
        target = SupabaseVectorStore(
            database_url=cfg.database_url,
            embedding_dimension=cfg.embedding_dimension,
            pool_min_size=cfg.db_pool_min_size,
            pool_max_size=cfg.db_pool_max_size,
            connect_timeout=cfg.db_connect_timeout,
        )
        owns_target = True
    else:
        target = supabase_store
        owns_target = False

    conn = sqlite3.connect(str(src_path))
    conn.row_factory = sqlite3.Row
    docs_migrated = 0
    docs_skipped = 0
    chunks_migrated = 0

    try:
        doc_rows = conn.execute(
            "SELECT id, document_name, file_path, file_hash, department_id FROM documents ORDER BY document_name"
        ).fetchall()

        for doc in doc_rows:
            existing = target.get_document_by_path(doc["file_path"])
            if (
                not force
                and existing is not None
                and existing.file_hash == doc["file_hash"]
                and existing.department_id == doc["department_id"]
            ):
                docs_skipped += 1
                continue

            chunk_rows = conn.execute(
                """
                SELECT content, embedding, page_number, chunk_index, metadata
                FROM document_chunks
                WHERE document_id = ?
                ORDER BY chunk_index ASC
                """,
                (doc["id"],),
            ).fetchall()

            chunks: List[DocumentChunk] = []
            vecs: List[np.ndarray] = []
            for cr in chunk_rows:
                meta: Dict[str, Any] = json.loads(cr["metadata"]) if cr["metadata"] else {}
                vec = np.frombuffer(cr["embedding"], dtype=np.float32).copy()
                chunks.append(
                    DocumentChunk(
                        content=cr["content"],
                        page_number=int(cr["page_number"]),
                        chunk_index=int(cr["chunk_index"]),
                        token_count=int(meta.get("token_count", 0)),
                        metadata=meta,
                    )
                )
                vecs.append(vec)

            emb_matrix = np.vstack(vecs) if vecs else np.zeros((0, cfg.embedding_dimension), dtype=np.float32)
            target.upsert_document_chunks(
                document_name=doc["document_name"],
                file_path=doc["file_path"],
                file_hash=doc["file_hash"],
                department_id=doc["department_id"],
                chunks=chunks,
                embeddings=emb_matrix,
            )
            docs_migrated += 1
            chunks_migrated += len(chunks)

        stats = target.get_stats()
        verified = (
            int(stats.get("documents", 0)) >= inspection.documents
            and int(stats.get("chunks", 0)) >= inspection.chunks
        )
        return MigrationReport(
            documents_inspected=inspection.documents,
            chunks_inspected=inspection.chunks,
            documents_migrated=docs_migrated,
            documents_skipped_unchanged=docs_skipped,
            chunks_migrated=chunks_migrated,
            target_documents_total=int(stats.get("documents", 0)),
            target_chunks_total=int(stats.get("chunks", 0)),
            verified=verified,
        )
    finally:
        conn.close()
        if owns_target:
            target.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate SQLite RAG chunks/embeddings to Supabase pgvector.")
    parser.add_argument("--sqlite-path", default=None, help="Path to source SQLite DB (defaults to SQLITE_DB_PATH)")
    parser.add_argument("--force", action="store_true", help="Re-upload even if file_hash already matches in Supabase")
    args = parser.parse_args(argv)

    report = migrate_sqlite_to_supabase(sqlite_path=args.sqlite_path, force=args.force)
    print(json.dumps(report.__dict__, indent=2))
    return 0 if report.verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
