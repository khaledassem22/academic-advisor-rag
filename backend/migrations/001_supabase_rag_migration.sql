-- =============================================================================
-- Academic Advisor RAG — Idempotent Supabase (PostgreSQL + pgvector) Migration
-- =============================================================================
-- Safe to run multiple times in Supabase SQL Editor or via migration runner.
-- Preserves all existing team tables (departments, courses, prerequisites) and
-- augments the shared documents / document_chunks tables with RAG-required
-- columns and indexes without dropping or overwriting existing data.
-- =============================================================================

-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Ensure core team tables exist (no-op if already created)
CREATE TABLE IF NOT EXISTS departments (
    id    SERIAL PRIMARY KEY,
    name  VARCHAR(150) NOT NULL UNIQUE,
    code  VARCHAR(10)  NOT NULL UNIQUE
);

INSERT INTO departments (name, code) VALUES
    ('Artificial Intelligence', 'AI'),
    ('Computer Science', 'CS')
ON CONFLICT (code) DO NOTHING;

-- 3. RAG documents table (matches team schema + file_hash for deduplication)
CREATE TABLE IF NOT EXISTS documents (
    id             SERIAL PRIMARY KEY,
    title          VARCHAR(255) NOT NULL,
    file_path      VARCHAR(500) NOT NULL UNIQUE,
    category       VARCHAR(100),
    department_id  INTEGER REFERENCES departments(id) ON DELETE SET NULL,
    file_hash      VARCHAR(64),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS file_hash VARCHAR(64);

CREATE INDEX IF NOT EXISTS ix_documents_department_id
    ON documents(department_id);

CREATE INDEX IF NOT EXISTS ix_documents_file_hash
    ON documents(file_hash);

-- 4. RAG document_chunks table (384-dim embeddings + department_id + metadata)
CREATE TABLE IF NOT EXISTS document_chunks (
    id             SERIAL PRIMARY KEY,
    document_id    INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    content        TEXT    NOT NULL,
    embedding      vector(384) NOT NULL,
    page_number    INTEGER CHECK (page_number >= 1),
    chunk_index    INTEGER NOT NULL CHECK (chunk_index >= 0),
    department_id  INTEGER REFERENCES departments(id) ON DELETE SET NULL,
    metadata       JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT uq_chunk_per_document UNIQUE (document_id, chunk_index)
);

ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL;

ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

-- Backfill chunk-level department_id from parent document if previously null
UPDATE document_chunks c
SET department_id = d.department_id
FROM documents d
WHERE c.document_id = d.id
  AND c.department_id IS NULL
  AND d.department_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS ix_document_chunks_document_id
    ON document_chunks(document_id);

CREATE INDEX IF NOT EXISTS ix_document_chunks_department_id
    ON document_chunks(department_id);

-- HNSW cosine similarity index (384-dim embeddings)
CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Optional GIN index for fast multilingual keyword pre-filtering
CREATE INDEX IF NOT EXISTS ix_document_chunks_content_tsv
    ON document_chunks USING gin (to_tsvector('simple', content));
