"""Vector storage backends: standalone SQLite+NumPy (default) and PostgreSQL+pgvector."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
import weakref
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

# Connections whose pgvector types are already registered. Weak references let
# closed or discarded pool connections disappear from the set automatically.
_VECTOR_READY: "weakref.WeakSet[Any]" = weakref.WeakSet()

import numpy as np

from .chunker import DocumentChunk
from .config import RAGConfig, get_config
from .document_loader import normalize_department_id
from .text_cleaner import compute_lexical_score, extract_search_tokens

_DSN_CRED_RE = re.compile(r"(postgresql(?:\+\w+)?://[^:/\s]+:)([^@/\s]+)(@)")


class DatabaseConnectionError(RuntimeError):
    """Raised when connecting to or querying the configured vector database fails."""


def sanitize_dsn(dsn: str) -> str:
    """Mask password in a PostgreSQL DSN before logging or raising errors."""
    return _DSN_CRED_RE.sub(r"\1***\3", dsn or "")


@dataclass(frozen=True)
class DocumentRecord:
    """Stored document record used for hash-based change detection."""

    id: Union[int, str]
    document_name: str
    file_path: str
    file_hash: str
    department_id: Optional[Union[int, str]]


@dataclass(frozen=True)
class StoredSearchHit:
    """Raw search match returned by a vector store backend."""

    id: Union[int, str]
    document_id: Union[int, str]
    document_name: str
    content: str
    page_number: int
    chunk_index: int
    department_id: Optional[Union[int, str]]
    similarity_score: float
    metadata: Dict[str, Any]


class BaseVectorStore(ABC):
    """Abstract vector store interface compatible with SQLite and PostgreSQL+pgvector."""

    @abstractmethod
    def get_document_by_path(self, file_path: str) -> Optional[DocumentRecord]:
        """Look up an ingested document by its canonical file path."""

    @abstractmethod
    def upsert_document_chunks(
        self,
        document_name: str,
        file_path: str,
        file_hash: str,
        department_id: Optional[str],
        chunks: Sequence[DocumentChunk],
        embeddings: np.ndarray,
    ) -> str:
        """Insert or replace a document and all of its chunks atomically."""

    @abstractmethod
    def similarity_search(
        self,
        query_embedding: np.ndarray,
        department_id: Optional[Union[int, str]],
        top_k: int = 10,
    ) -> List[StoredSearchHit]:
        """Search chunks by cosine similarity filtered by department + shared (NULL) docs."""

    @abstractmethod
    def keyword_search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        department_id: Optional[Union[int, str]],
        top_k: int = 10,
    ) -> List[StoredSearchHit]:
        """Search department-eligible chunks by normalized Arabic/English lexical terms."""

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Return counts of stored documents and chunks."""

    @abstractmethod
    def clear(self) -> None:
        """Delete all stored documents and chunks."""


class SQLiteVectorStore(BaseVectorStore):
    """Standalone SQLite + NumPy vector store matching the pgvector schema."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    document_name TEXT NOT NULL,
                    file_path TEXT NOT NULL UNIQUE,
                    file_hash TEXT NOT NULL,
                    department_id TEXT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    department_id TEXT NULL,
                    metadata TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_department
                    ON document_chunks(department_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_document
                    ON document_chunks(document_id);
                """
            )

    def get_document_by_path(self, file_path: str) -> Optional[DocumentRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, document_name, file_path, file_hash, department_id FROM documents WHERE file_path = ?",
                (file_path,),
            ).fetchone()
        if row is None:
            return None
        return DocumentRecord(
            id=row["id"],
            document_name=row["document_name"],
            file_path=row["file_path"],
            file_hash=row["file_hash"],
            department_id=row["department_id"],
        )

    def upsert_document_chunks(
        self,
        document_name: str,
        file_path: str,
        file_hash: str,
        department_id: Optional[str],
        chunks: Sequence[DocumentChunk],
        embeddings: np.ndarray,
    ) -> str:
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        norm_dept = normalize_department_id(department_id)
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM documents WHERE file_path = ?",
                (file_path,),
            ).fetchone()
            if existing is not None:
                doc_id = existing["id"]
                conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))
                conn.execute(
                    """
                    UPDATE documents
                    SET document_name = ?, file_hash = ?, department_id = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (document_name, file_hash, norm_dept, now_iso, doc_id),
                )
            else:
                doc_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO documents (id, document_name, file_path, file_hash, department_id, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (doc_id, document_name, file_path, file_hash, norm_dept, now_iso),
                )

            rows = []
            for chunk, vec in zip(chunks, embeddings):
                meta = dict(chunk.metadata)
                meta["document_name"] = document_name
                meta["department_id"] = norm_dept
                vec_bytes = np.asarray(vec, dtype=np.float32).tobytes()
                rows.append(
                    (
                        str(uuid.uuid4()),
                        doc_id,
                        chunk.content,
                        vec_bytes,
                        chunk.page_number,
                        chunk.chunk_index,
                        norm_dept,
                        json.dumps(meta, ensure_ascii=False),
                    )
                )

            conn.executemany(
                """
                INSERT INTO document_chunks (
                    id, document_id, content, embedding, page_number, chunk_index, department_id, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        return doc_id

    def _fetch_department_rows(self, norm_dept: Optional[str]) -> List[sqlite3.Row]:
        with self._connect() as conn:
            if norm_dept is None:
                return conn.execute(
                    """
                    SELECT c.id, c.document_id, d.document_name, c.content, c.embedding,
                           c.page_number, c.chunk_index, c.department_id, c.metadata
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.department_id IS NULL
                    """
                ).fetchall()
            return conn.execute(
                """
                SELECT c.id, c.document_id, d.document_name, c.content, c.embedding,
                       c.page_number, c.chunk_index, c.department_id, c.metadata
                FROM document_chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.department_id = ? OR c.department_id IS NULL
                """,
                (norm_dept,),
            ).fetchall()

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        department_id: Optional[Union[int, str]],
        top_k: int = 10,
    ) -> List[StoredSearchHit]:
        norm_dept = normalize_department_id(department_id)
        query_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm > 0:
            query_vec = query_vec / q_norm

        rows = self._fetch_department_rows(norm_dept)

        if not rows:
            return []

        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        matrix = matrix / norms
        scores = matrix @ query_vec

        k = min(top_k, len(rows))
        top_indices = np.argsort(scores)[::-1][:k]

        hits: List[StoredSearchHit] = []
        for idx in top_indices:
            row = rows[int(idx)]
            meta = json.loads(row["metadata"]) if row["metadata"] else {}
            hits.append(
                StoredSearchHit(
                    id=row["id"],
                    document_id=row["document_id"],
                    document_name=row["document_name"],
                    content=row["content"],
                    page_number=int(row["page_number"]),
                    chunk_index=int(row["chunk_index"]),
                    department_id=row["department_id"],
                    similarity_score=float(scores[int(idx)]),
                    metadata=meta,
                )
            )
        return hits

    def keyword_search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        department_id: Optional[Union[int, str]],
        top_k: int = 10,
    ) -> List[StoredSearchHit]:
        norm_dept = normalize_department_id(department_id)
        query_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm > 0:
            query_vec = query_vec / q_norm

        rows = self._fetch_department_rows(norm_dept)

        scored: List[tuple[float, float, sqlite3.Row]] = []
        for row in rows:
            lex = compute_lexical_score(query_text, row["content"])
            if lex <= 0.0:
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            v_norm = float(np.linalg.norm(vec))
            dense = float((vec / v_norm) @ query_vec) if v_norm > 0 else 0.0
            scored.append((lex, dense, row))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        hits: List[StoredSearchHit] = []
        for _, dense, row in scored[:top_k]:
            meta = json.loads(row["metadata"]) if row["metadata"] else {}
            hits.append(
                StoredSearchHit(
                    id=row["id"],
                    document_id=row["document_id"],
                    document_name=row["document_name"],
                    content=row["content"],
                    page_number=int(row["page_number"]),
                    chunk_index=int(row["chunk_index"]),
                    department_id=row["department_id"],
                    similarity_score=dense,
                    metadata=meta,
                )
            )
        return hits

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            dept_rows = conn.execute(
                "SELECT COALESCE(department_id, 'SHARED') AS dept, COUNT(*) AS cnt FROM document_chunks GROUP BY dept"
            ).fetchall()
        return {
            "backend": "sqlite",
            "documents": int(doc_count),
            "chunks": int(chunk_count),
            "chunks_by_department": {r["dept"]: int(r["cnt"]) for r in dept_rows},
        }

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM document_chunks")
            conn.execute("DELETE FROM documents")


def _ensure_vector_types(conn: Any) -> None:
    """Register pgvector on this connection once, leaving no transaction open.

    Runs after the connection is checked out of the pool. It must not run inside
    the pool's `configure` callback: that callback runs in the pool's background
    worker, and any failure there is logged and surfaces only as PoolTimeout.
    """
    if conn in _VECTOR_READY:
        return
    from pgvector.psycopg import register_vector
    from psycopg.pq import TransactionStatus

    register_vector(conn)
    if conn.pgconn.transaction_status != TransactionStatus.IDLE:
        conn.commit()  # only the registration queries; the caller has not run anything yet
    _VECTOR_READY.add(conn)


class SupabaseVectorStore(BaseVectorStore):
    """Supabase PostgreSQL + pgvector backend aligned with the team's relational schema."""

    def __init__(
        self,
        database_url: str,
        embedding_dimension: int = 384,
        pool_min_size: int = 1,
        pool_max_size: int = 5,
        connect_timeout: int = 10,
        ensure_schema: bool = True,
    ) -> None:
        if not database_url:
            raise ValueError("DATABASE_URL is required for SupabaseVectorStore")
        self.database_url = database_url
        self.embedding_dimension = embedding_dimension
        self.pool_min_size = pool_min_size
        self.pool_max_size = pool_max_size
        self.connect_timeout = connect_timeout
        self._pool = self._create_pool()
        self._dept_code_to_id: Dict[str, int] = {}
        self._dept_id_to_code: Dict[int, str] = {}
        if ensure_schema:
            self._init_schema()
        self._refresh_department_cache()

    def _create_pool(self):
        try:
            from psycopg_pool import ConnectionPool
        except ImportError:
            return None

        try:
            return ConnectionPool(
                conninfo=self.database_url,
                min_size=self.pool_min_size,
                max_size=self.pool_max_size,
                timeout=float(self.connect_timeout),
                kwargs={"connect_timeout": self.connect_timeout},
                open=True,
            )
        except Exception as exc:
            raise DatabaseConnectionError(
                f"Failed to initialize Supabase connection pool ({sanitize_dsn(self.database_url)}): "
                f"{exc.__class__.__name__}: {exc}"
            ) from exc

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        try:
            if self._pool is not None:
                with self._pool.connection() as conn:
                    _ensure_vector_types(conn)
                    yield conn
                return

            import psycopg

            with psycopg.connect(self.database_url, connect_timeout=self.connect_timeout) as conn:
                _ensure_vector_types(conn)
                yield conn
        except DatabaseConnectionError:
            raise
        except Exception as exc:
            raise DatabaseConnectionError(
                f"Supabase PostgreSQL connection error ({sanitize_dsn(self.database_url)}): "
                f"{exc.__class__.__name__}: {exc}"
            ) from exc

    def close(self) -> None:
        """Close the connection pool cleanly."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def _init_schema(self) -> None:
        """Apply idempotent RAG schema additions without altering unrelated team tables."""
        with self._connection() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS departments (
                    id SERIAL PRIMARY KEY,
                    name VARCHAR(150) NOT NULL UNIQUE,
                    code VARCHAR(10) NOT NULL UNIQUE
                );
                """
            )
            conn.execute(
                """
                INSERT INTO departments (name, code) VALUES
                    ('Artificial Intelligence', 'AI'),
                    ('Computer Science', 'CS')
                ON CONFLICT (code) DO NOTHING;
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    title VARCHAR(255) NOT NULL,
                    file_path VARCHAR(500) NOT NULL UNIQUE,
                    category VARCHAR(100),
                    department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL,
                    file_hash VARCHAR(64),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                """
            )
            conn.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS file_hash VARCHAR(64);")
            conn.execute("CREATE INDEX IF NOT EXISTS ix_documents_department_id ON documents(department_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS ix_documents_file_hash ON documents(file_hash);")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id SERIAL PRIMARY KEY,
                    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    content TEXT NOT NULL,
                    embedding vector({self.embedding_dimension}) NOT NULL,
                    page_number INTEGER CHECK (page_number >= 1),
                    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                    department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    CONSTRAINT uq_chunk_per_document UNIQUE (document_id, chunk_index)
                );
                """
            )
            conn.execute(
                "ALTER TABLE document_chunks "
                "ADD COLUMN IF NOT EXISTS department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL;"
            )
            conn.execute(
                "ALTER TABLE document_chunks "
                "ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS ix_document_chunks_document_id ON document_chunks(document_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS ix_document_chunks_department_id ON document_chunks(department_id);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw "
                "ON document_chunks USING hnsw (embedding vector_cosine_ops) "
                "WITH (m = 16, ef_construction = 64);"
            )
            conn.commit()

    def _refresh_department_cache(self) -> None:
        with self._connection() as conn:
            rows = conn.execute("SELECT id, code FROM departments").fetchall()
        self._dept_code_to_id = {str(code).strip().upper(): int(dept_id) for dept_id, code in rows}
        self._dept_id_to_code = {int(dept_id): str(code).strip().upper() for dept_id, code in rows}

    def _resolve_department_pk(self, department_id: Optional[Union[int, str]]) -> Optional[int]:
        """Resolve an int or code ('AI'/'CS'/1/2) to the `departments.id` integer FK."""
        norm = normalize_department_id(department_id)
        if norm is None:
            return None
        if norm in self._dept_code_to_id:
            return self._dept_code_to_id[norm]
        if norm.isdigit():
            dept_pk = int(norm)
            return dept_pk if dept_pk > 0 else None
        # Refresh once in case a department row was added externally
        self._refresh_department_cache()
        if norm in self._dept_code_to_id:
            return self._dept_code_to_id[norm]
        raise ValueError(f"Unknown department_id '{department_id}' not found in departments table.")

    def _format_department_out(self, dept_pk: Optional[int]) -> Optional[str]:
        if dept_pk is None:
            return None
        return self._dept_id_to_code.get(int(dept_pk), str(dept_pk))

    def get_document_by_path(self, file_path: str) -> Optional[DocumentRecord]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT id, title, file_path, COALESCE(file_hash, ''), department_id "
                "FROM documents WHERE file_path = %s",
                (file_path,),
            ).fetchone()
        if row is None:
            return None
        return DocumentRecord(
            id=int(row[0]),
            document_name=row[1],
            file_path=row[2],
            file_hash=row[3],
            department_id=self._format_department_out(row[4]),
        )

    def upsert_document_chunks(
        self,
        document_name: str,
        file_path: str,
        file_hash: str,
        department_id: Optional[Union[int, str]],
        chunks: Sequence[DocumentChunk],
        embeddings: np.ndarray,
        category: Optional[str] = "academic_guide",
    ) -> Union[int, str]:
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        dept_pk = self._resolve_department_pk(department_id)
        dept_code = self._format_department_out(dept_pk)

        with self._connection() as conn:
            row = conn.execute(
                """
                INSERT INTO documents (title, file_path, category, department_id, file_hash)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (file_path) DO UPDATE SET
                    title = EXCLUDED.title,
                    category = COALESCE(EXCLUDED.category, documents.category),
                    department_id = EXCLUDED.department_id,
                    file_hash = EXCLUDED.file_hash
                RETURNING id
                """,
                (document_name, file_path, category, dept_pk, file_hash),
            ).fetchone()
            doc_id = int(row[0])

            conn.execute("DELETE FROM document_chunks WHERE document_id = %s", (doc_id,))

            with conn.cursor() as cur:
                for chunk, vec in zip(chunks, embeddings):
                    meta = dict(chunk.metadata)
                    meta["document_name"] = document_name
                    meta["department_id"] = dept_code
                    cur.execute(
                        """
                        INSERT INTO document_chunks (
                            document_id, content, embedding, page_number, chunk_index, department_id, metadata
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                        ON CONFLICT (document_id, chunk_index) DO UPDATE SET
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding,
                            page_number = EXCLUDED.page_number,
                            department_id = EXCLUDED.department_id,
                            metadata = EXCLUDED.metadata
                        """,
                        (
                            doc_id,
                            chunk.content,
                            np.asarray(vec, dtype=np.float32).tolist(),
                            chunk.page_number,
                            chunk.chunk_index,
                            dept_pk,
                            json.dumps(meta, ensure_ascii=False),
                        ),
                    )
            conn.commit()
        return doc_id

    @staticmethod
    def _dept_where_clause(dept_pk: Optional[int]) -> tuple[str, tuple[Any, ...]]:
        if dept_pk is None:
            return "COALESCE(c.department_id, d.department_id) IS NULL", ()
        return "(COALESCE(c.department_id, d.department_id) = %s OR COALESCE(c.department_id, d.department_id) IS NULL)", (dept_pk,)

    def _rows_to_hits(self, rows: Sequence[Any]) -> List[StoredSearchHit]:
        hits: List[StoredSearchHit] = []
        for r in rows:
            meta = r[8] if isinstance(r[8], dict) else (json.loads(r[8]) if r[8] else {})
            hits.append(
                StoredSearchHit(
                    id=int(r[0]),
                    document_id=int(r[1]),
                    document_name=meta.get("document_name") or r[2],
                    content=r[3],
                    page_number=int(r[4]),
                    chunk_index=int(r[5]),
                    department_id=self._format_department_out(r[6]),
                    similarity_score=float(r[7]),
                    metadata=meta,
                )
            )
        return hits

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        department_id: Optional[Union[int, str]],
        top_k: int = 10,
    ) -> List[StoredSearchHit]:
        dept_pk = self._resolve_department_pk(department_id)
        vec_list = np.asarray(query_embedding, dtype=np.float32).tolist()
        where_sql, where_params = self._dept_where_clause(dept_pk)

        sql = f"""
            SELECT c.id, c.document_id, d.title, c.content, c.page_number,
                   c.chunk_index, COALESCE(c.department_id, d.department_id) AS dept_id,
                   1 - (c.embedding <=> %s::vector) AS similarity_score,
                   c.metadata
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """
        params = (vec_list, *where_params, vec_list, top_k)
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return self._rows_to_hits(rows)

    def keyword_search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        department_id: Optional[Union[int, str]],
        top_k: int = 10,
    ) -> List[StoredSearchHit]:
        terms = extract_search_tokens(query_text, include_synonyms=True)
        if not terms:
            return []

        dept_pk = self._resolve_department_pk(department_id)
        vec_list = np.asarray(query_embedding, dtype=np.float32).tolist()
        patterns = [f"%{t}%" for t in terms[:12]]
        where_sql, where_params = self._dept_where_clause(dept_pk)

        sql = f"""
            SELECT c.id, c.document_id, d.title, c.content, c.page_number,
                   c.chunk_index, COALESCE(c.department_id, d.department_id) AS dept_id,
                   1 - (c.embedding <=> %s::vector) AS similarity_score,
                   c.metadata
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {where_sql}
              AND c.content ILIKE ANY(%s)
            LIMIT %s
        """
        params = (vec_list, *where_params, patterns, max(top_k * 3, 30))
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        hits = self._rows_to_hits(rows)
        hits.sort(
            key=lambda h: (compute_lexical_score(query_text, h.content), h.similarity_score),
            reverse=True,
        )
        return hits[:top_k]

    def get_stats(self) -> Dict[str, Any]:
        with self._connection() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            dept_rows = conn.execute(
                """
                SELECT COALESCE(dep.code, 'SHARED') AS dept, COUNT(*) AS cnt
                FROM document_chunks c
                JOIN documents d ON d.id = c.document_id
                LEFT JOIN departments dep ON dep.id = COALESCE(c.department_id, d.department_id)
                GROUP BY dept
                """
            ).fetchall()
        return {
            "backend": "supabase",
            "documents": int(doc_count),
            "chunks": int(chunk_count),
            "chunks_by_department": {r[0]: int(r[1]) for r in dept_rows},
        }

    def clear(self) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM document_chunks")
            conn.execute("DELETE FROM documents")
            conn.commit()


# Backwards-compatible alias
PgVectorStore = SupabaseVectorStore


def get_vector_store(config: Optional[RAGConfig] = None) -> BaseVectorStore:
    """Instantiate the configured vector store backend ('supabase' or 'sqlite')."""
    cfg = config or get_config()
    if cfg.vector_store_backend in {"supabase", "pgvector", "postgres", "postgresql"}:
        if not cfg.database_url:
            raise ValueError(
                "RAG_VECTOR_STORE='supabase' requires DATABASE_URL to be set "
                "(or set RAG_VECTOR_STORE=sqlite for local testing)."
            )
        return SupabaseVectorStore(
            database_url=cfg.database_url,
            embedding_dimension=cfg.embedding_dimension,
            pool_min_size=cfg.db_pool_min_size,
            pool_max_size=cfg.db_pool_max_size,
            connect_timeout=cfg.db_connect_timeout,
        )
    if cfg.vector_store_backend == "sqlite":
        return SQLiteVectorStore(db_path=cfg.sqlite_db_path)
    raise ValueError(f"Unsupported RAG_VECTOR_STORE backend: {cfg.vector_store_backend}")
