"""Tests for Supabase pgvector integration, backend switching, and SQLite migration."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from rag.chunker import DocumentChunk
from rag.config import RAGConfig, get_config
from rag.migrate_sqlite_to_supabase import inspect_sqlite_store, migrate_sqlite_to_supabase
from rag.retriever import retrieve_context
from rag.vector_store import (
    DatabaseConnectionError,
    SQLiteVectorStore,
    SupabaseVectorStore,
    get_vector_store,
    sanitize_dsn,
)

SQLITE_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "rag_store.db"


class _FakeCursor:
    def __init__(self, store: "_FakeSupabaseBackend") -> None:
        self.store = store
        self._rows: List[Tuple[Any, ...]] = []

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> "_FakeCursor":
        self._rows = self.store.execute(sql, params)
        return self

    def fetchone(self) -> Optional[Tuple[Any, ...]]:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> List[Tuple[Any, ...]]:
        return list(self._rows)

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


class _FakeConnection:
    def __init__(self, store: "_FakeSupabaseBackend") -> None:
        self.store = store

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> _FakeCursor:
        return _FakeCursor(self.store).execute(sql, params)

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.store)

    def commit(self) -> None:
        return None


class _FakeSupabaseBackend:
    """In-memory relational simulator enforcing the exact Supabase schema & SQL contracts."""

    def __init__(self) -> None:
        self.departments: Dict[int, Tuple[str, str]] = {
            1: ("Artificial Intelligence", "AI"),
            2: ("Computer Science", "CS"),
        }
        self.documents: Dict[int, Dict[str, Any]] = {}
        self.chunks: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._next_doc_id = 1
        self._next_chunk_id = 1
        self.queries_executed: List[str] = []

    def execute(self, sql: str, params: Tuple[Any, ...] = ()) -> List[Tuple[Any, ...]]:
        norm_sql = " ".join(sql.split())
        self.queries_executed.append(norm_sql)

        if norm_sql.startswith("SELECT id, code FROM departments"):
            return [(did, val[1]) for did, val in sorted(self.departments.items())]

        if norm_sql.startswith("SELECT id, title, file_path"):
            file_path = params[0]
            for did, doc in self.documents.items():
                if doc["file_path"] == file_path:
                    return [(did, doc["title"], doc["file_path"], doc["file_hash"] or "", doc["department_id"])]
            return []

        if norm_sql.startswith("INSERT INTO documents"):
            title, file_path, category, dept_id, file_hash = params
            for did, doc in self.documents.items():
                if doc["file_path"] == file_path:
                    doc.update(
                        {
                            "title": title,
                            "category": category or doc["category"],
                            "department_id": dept_id,
                            "file_hash": file_hash,
                        }
                    )
                    return [(did,)]
            did = self._next_doc_id
            self._next_doc_id += 1
            self.documents[did] = {
                "id": did,
                "title": title,
                "file_path": file_path,
                "category": category,
                "department_id": dept_id,
                "file_hash": file_hash,
            }
            return [(did,)]

        if norm_sql.startswith("DELETE FROM document_chunks WHERE document_id"):
            did = params[0]
            for key in [k for k in self.chunks if k[0] == did]:
                del self.chunks[key]
            return []

        if norm_sql.startswith("INSERT INTO document_chunks"):
            doc_id, content, emb, page_num, chunk_idx, dept_id, meta_json = params
            arr = np.asarray(emb, dtype=np.float32)
            assert arr.shape == (384,), f"Expected 384-dim vector, got {arr.shape}"
            key = (int(doc_id), int(chunk_idx))
            cid = self.chunks[key]["id"] if key in self.chunks else self._next_chunk_id
            if key not in self.chunks:
                self._next_chunk_id += 1
            self.chunks[key] = {
                "id": cid,
                "document_id": int(doc_id),
                "content": content,
                "embedding": arr,
                "page_number": int(page_num),
                "chunk_index": int(chunk_idx),
                "department_id": dept_id,
                "metadata": json.loads(meta_json),
            }
            return []

        if "ORDER BY c.embedding <=> %s::vector LIMIT %s" in norm_sql:
            q_vec = np.asarray(params[0], dtype=np.float32)
            dept_filter = params[1] if len(params) == 4 else None
            limit = int(params[-1])
            return self._search_rows(q_vec, dept_filter, limit=limit)

        if "AND c.content ILIKE ANY(%s)" in norm_sql:
            q_vec = np.asarray(params[0], dtype=np.float32)
            has_dept = len(params) == 4
            dept_filter = params[1] if has_dept else None
            patterns = params[2 if has_dept else 1]
            limit = int(params[-1])
            needles = [p.strip("%").lower() for p in patterns]
            return self._search_rows(q_vec, dept_filter, needles=needles, limit=limit)

        if norm_sql == "SELECT COUNT(*) FROM documents":
            return [(len(self.documents),)]
        if norm_sql == "SELECT COUNT(*) FROM document_chunks":
            return [(len(self.chunks),)]
        if "GROUP BY dept" in norm_sql:
            counts: Dict[str, int] = {}
            for ch in self.chunks.values():
                doc = self.documents[ch["document_id"]]
                eff = ch["department_id"] if ch["department_id"] is not None else doc["department_id"]
                code = self.departments[eff][1] if eff is not None else "SHARED"
                counts[code] = counts.get(code, 0) + 1
            return list(counts.items())

        raise AssertionError(f"Unexpected SQL in test: {norm_sql}")

    def _search_rows(
        self,
        q_vec: np.ndarray,
        dept_filter: Optional[int],
        needles: Optional[List[str]] = None,
        limit: int = 10,
    ) -> List[Tuple[Any, ...]]:
        q_norm = q_vec / (np.linalg.norm(q_vec) or 1.0)
        scored = []
        for ch in self.chunks.values():
            doc = self.documents[ch["document_id"]]
            eff_dept = ch["department_id"] if ch["department_id"] is not None else doc["department_id"]
            if dept_filter is None:
                if eff_dept is not None:
                    continue
            else:
                if eff_dept not in (dept_filter, None):
                    continue
            if needles is not None:
                low = ch["content"].lower()
                if not any(n in low for n in needles):
                    continue
            v = ch["embedding"]
            sim = float((v / (np.linalg.norm(v) or 1.0)) @ q_norm)
            scored.append(
                (
                    sim,
                    (
                        ch["id"],
                        ch["document_id"],
                        doc["title"],
                        ch["content"],
                        ch["page_number"],
                        ch["chunk_index"],
                        eff_dept,
                        sim,
                        ch["metadata"],
                    ),
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [row for _, row in scored[:limit]]


def _make_fake_supabase_store() -> tuple[SupabaseVectorStore, _FakeSupabaseBackend]:
    backend = _FakeSupabaseBackend()
    store = SupabaseVectorStore.__new__(SupabaseVectorStore)
    store.database_url = "postgresql://postgres:secret@db.example.supabase.co:5432/postgres"
    store.embedding_dimension = 384
    store.pool_min_size = 1
    store.pool_max_size = 5
    store.connect_timeout = 10
    store._pool = None
    store._dept_code_to_id = {}
    store._dept_id_to_code = {}

    @contextmanager
    def _fake_conn():
        yield _FakeConnection(backend)

    store._connection = _fake_conn  # type: ignore[method-assign]
    store._refresh_department_cache()
    return store, backend


def test_dsn_sanitization_masks_credentials():
    raw = "postgresql://postgres.abc:SuperSecretPass123@aws-0-eu.pooler.supabase.com:5432/postgres?sslmode=require"
    safe = sanitize_dsn(raw)
    assert "SuperSecretPass123" not in safe
    assert "***" in safe
    assert "aws-0-eu.pooler.supabase.com" in safe


def test_config_backend_switching(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_VECTOR_STORE", "sqlite")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    cfg_sqlite = get_config()
    assert cfg_sqlite.vector_store_backend == "sqlite"
    assert isinstance(get_vector_store(cfg_sqlite), SQLiteVectorStore)

    monkeypatch.setenv("RAG_VECTOR_STORE", "supabase")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    cfg_supa = get_config()
    assert cfg_supa.vector_store_backend == "supabase"
    with pytest.raises(ValueError, match="DATABASE_URL"):
        get_vector_store(cfg_supa)

    # Connection failures must never leak credentials
    with pytest.raises(DatabaseConnectionError) as exc_info:
        SupabaseVectorStore(
            database_url="postgresql://user:TopSecret999@127.0.0.1:1/postgres",
            connect_timeout=1,
        )
    assert "TopSecret999" not in str(exc_info.value)


def test_supabase_store_department_filtering_and_retrieval():
    store, backend = _make_fake_supabase_store()
    cfg = RAGConfig(
        pdf_dir=Path("data/pdfs"),
        chunk_size_tokens=600,
        chunk_overlap_tokens=90,
        embedding_model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        embedding_backend="auto",
        embedding_dimension=384,
        vector_store_backend="supabase",
        sqlite_db_path=Path("data/rag_store.db"),
        database_url="postgresql://mock",
        db_pool_min_size=1,
        db_pool_max_size=2,
        db_connect_timeout=5,
        top_k=3,
        similarity_threshold=0.0,
        max_context_tokens=1800,
        enable_ocr=False,
        ocr_min_text_chars=200,
        ocr_dpi=220,
    )

    from rag.embeddings import embed_texts

    shared_chunk = [DocumentChunk("Shared regulation: minimum CGPA is 2.00.", page_number=37, chunk_index=0, token_count=10)]
    ai_chunk = [DocumentChunk("AI track: Deep Learning AI424 requires AI216.", page_number=56, chunk_index=0, token_count=12)]
    cs_chunk = [DocumentChunk("CS track: Compiler Design CS401.", page_number=12, chunk_index=0, token_count=8)]

    store.upsert_document_chunks("Shared.pdf", "/docs/Shared.pdf", "h_shared", None, shared_chunk, embed_texts([shared_chunk[0].content]))
    store.upsert_document_chunks("AI.pdf", "/docs/AI.pdf", "h_ai", "AI", ai_chunk, embed_texts([ai_chunk[0].content]))
    store.upsert_document_chunks("CS.pdf", "/docs/CS.pdf", "h_cs", 2, cs_chunk, embed_texts([cs_chunk[0].content]))

    ai_results = retrieve_context("Deep Learning AI424 CGPA Compiler", department_id=1, top_k=5, config=cfg, vector_store=store)
    ai_docs = {r["document_name"] for r in ai_results}
    assert {"AI.pdf", "Shared.pdf"} <= ai_docs
    assert "CS.pdf" not in ai_docs

    cs_results = retrieve_context("Compiler Design Deep Learning CGPA", department_id="CS", top_k=5, config=cfg, vector_store=store)
    cs_docs = {r["document_name"] for r in cs_results}
    assert {"CS.pdf", "Shared.pdf"} <= cs_docs
    assert "AI.pdf" not in cs_docs


def test_sqlite_inspection_and_idempotent_migration():
    assert SQLITE_DB_PATH.exists(), f"Missing SQLite store at {SQLITE_DB_PATH}"
    inspection = inspect_sqlite_store(SQLITE_DB_PATH, expected_dimension=384)
    assert inspection.documents == 1
    assert inspection.chunks == 93
    assert inspection.embedding_dimensions == [384]
    assert inspection.duplicate_chunks == 0

    store, backend = _make_fake_supabase_store()
    first = migrate_sqlite_to_supabase(sqlite_path=SQLITE_DB_PATH, supabase_store=store)
    assert first.verified is True
    assert first.documents_migrated == 1
    assert first.chunks_migrated == 93
    assert first.target_documents_total == 1
    assert first.target_chunks_total == 93

    # Re-running migration must skip unchanged documents and create zero duplicates
    second = migrate_sqlite_to_supabase(sqlite_path=SQLITE_DB_PATH, supabase_store=store)
    assert second.verified is True
    assert second.documents_migrated == 0
    assert second.documents_skipped_unchanged == 1
    assert second.chunks_migrated == 0
    assert second.target_chunks_total == 93

    # Verify preserved page numbers and chunk metadata on Page 56 & 62
    p56 = next(c for c in backend.chunks.values() if c["page_number"] == 56)
    assert "Deep Learning" in p56["content"]
    assert p56["metadata"]["document_name"] == "Student Guide.pdf"
    assert p56["embedding"].shape == (384,)

    # Verify real queries retrieve accurate chunks from migrated SupabaseVectorStore
    cfg = get_config()
    dl_hits = retrieve_context("ما هي متطلبات دخول مادة Deep Learning؟", department_id=1, top_k=3, config=cfg, vector_store=store)
    assert any("Deep Learning" in h["content"] and "AI216" in h["content"] and h["page_number"] in {56, 62} for h in dl_hits)

    lvl3_hits = retrieve_context("ما هي مواد المستوى الثالث؟", department_id="AI", top_k=3, config=cfg, vector_store=store)
    assert any("المستوى الثالث" in h["content"] for h in lvl3_hits)

    ml_hits = retrieve_context("What are the prerequisites for Machine Learning?", department_id=1, top_k=3, config=cfg, vector_store=store)
    assert any("Machine" in h["content"] and "AI127" in h["content"] and h["page_number"] == 49 for h in ml_hits)

    dl_cr_hits = retrieve_context("كم عدد الساعات المعتمدة لمادة Deep Learning؟", department_id="AI", top_k=3, config=cfg, vector_store=store)
    assert any("Deep Learning" in h["content"] and h["page_number"] in {56, 62} for h in dl_cr_hits)

    cgpa_hits = retrieve_context("What is the minimum CGPA required to graduate?", department_id=2, top_k=3, config=cfg, vector_store=store)
    assert any("CGPA" in h["content"] and "2.00" in h["content"] and h["page_number"] == 37 for h in cgpa_hits)


@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="Live Supabase DATABASE_URL not configured")
def test_live_supabase_roundtrip():
    cfg = get_config()
    store = SupabaseVectorStore(
        database_url=cfg.database_url or "",
        embedding_dimension=cfg.embedding_dimension,
    )
    try:
        stats = store.get_stats()
        assert stats["backend"] == "supabase"
        hits = retrieve_context("ما هي متطلبات دخول مادة Deep Learning؟", department_id=1, top_k=3, config=cfg, vector_store=store)
        assert len(hits) >= 1
    finally:
        store.close()
