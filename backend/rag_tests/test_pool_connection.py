"""Pooled Supabase connections with pgvector. Read-only. Needs POOL_TEST_DATABASE_URL.

The URL is deliberately separate from DATABASE_URL so these tests never run
against production by accident. Point it at a test database or a read-only role.
"""
import os

import numpy as np
import pytest

from rag.vector_store import SupabaseVectorStore

DSN = os.getenv("POOL_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DSN, reason="POOL_TEST_DATABASE_URL not set")


@pytest.fixture()
def store():
    s = SupabaseVectorStore(DSN, embedding_dimension=384, pool_min_size=1, pool_max_size=3,
                            connect_timeout=10, ensure_schema=False)
    yield s
    s.close()


def test_direct_connection_registers_vector_and_reads_departments():
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(DSN, connect_timeout=10) as conn:
        register_vector(conn)
        rows = conn.execute("SELECT id, code FROM departments ORDER BY id").fetchall()
    assert rows


def test_pool_has_no_configure_callback(store):
    assert store._pool._configure is None


def test_pooled_departments_match_direct_query(store):
    assert store._dept_code_to_id, "department cache is empty"
    with store._connection() as conn:
        rows = conn.execute("SELECT id, code FROM departments").fetchall()
    assert {str(c).strip().upper(): int(i) for i, c in rows} == store._dept_code_to_id


def test_vector_round_trip_through_pool(store):
    vector = np.arange(384, dtype=np.float32) / 384
    with store._connection() as conn:
        got = conn.execute("SELECT %s::vector", (vector,)).fetchone()[0]
    values = got.to_numpy() if hasattr(got, "to_numpy") else np.asarray(got)
    assert values.shape == (384,)
    assert np.allclose(values, vector)


def test_repeated_acquisitions_reuse_pool_without_leaks(store):
    for _ in range(50):
        with store._connection() as conn:
            assert conn.execute("SELECT 1").fetchone()[0] == 1
    stats = store._pool.get_stats()
    assert stats["pool_size"] <= 3
    assert stats.get("requests_errors", 0) == 0
    assert stats["pool_available"] == stats["pool_size"]  # everything returned


def test_close_shuts_pool_down_cleanly():
    s = SupabaseVectorStore(DSN, pool_max_size=2, ensure_schema=False)
    pool = s._pool
    with s._connection() as conn:
        conn.execute("SELECT 1")
    s.close()
    assert s._pool is None
    assert pool.closed
