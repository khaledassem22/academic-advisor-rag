CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE departments (
    id    SERIAL PRIMARY KEY,
    name  VARCHAR(150) NOT NULL UNIQUE,
    code  VARCHAR(10)  NOT NULL UNIQUE
);

CREATE TABLE courses (
    id             SERIAL PRIMARY KEY,
    name           VARCHAR(200) NOT NULL,
    code           VARCHAR(20)  NOT NULL UNIQUE,
    credit_hours   SMALLINT     NOT NULL CHECK (credit_hours > 0),
    level          SMALLINT     NOT NULL CHECK (level >= 1),
    department_id  INTEGER      NOT NULL
                   REFERENCES departments(id) ON DELETE RESTRICT
);
CREATE INDEX ix_courses_department_id ON courses(department_id);

CREATE TABLE prerequisites (
    id                      SERIAL PRIMARY KEY,
    course_id               INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    prerequisite_course_id  INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    CONSTRAINT uq_prerequisite_pair UNIQUE (course_id, prerequisite_course_id),
    CONSTRAINT ck_not_self_prerequisite CHECK (course_id <> prerequisite_course_id)
);
CREATE INDEX ix_prerequisites_course_id ON prerequisites(course_id);
CREATE INDEX ix_prerequisites_prereq_id ON prerequisites(prerequisite_course_id);

CREATE TABLE documents (
    id             SERIAL PRIMARY KEY,
    title          VARCHAR(255) NOT NULL,
    file_path      VARCHAR(500) NOT NULL UNIQUE,
    category       VARCHAR(100),
    department_id  INTEGER REFERENCES departments(id) ON DELETE SET NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ix_documents_department_id ON documents(department_id);


CREATE TABLE document_chunks (
    id           SERIAL PRIMARY KEY,
    document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    content      TEXT    NOT NULL,
    embedding    vector(384) NOT NULL,
    page_number  INTEGER CHECK (page_number >= 1),
    chunk_index  INTEGER NOT NULL CHECK (chunk_index >= 0),
    CONSTRAINT uq_chunk_per_document UNIQUE (document_id, chunk_index)
);
CREATE INDEX ix_document_chunks_document_id ON document_chunks(document_id);

CREATE INDEX ix_document_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

    INSERT INTO departments (name, code) VALUES
    ('Artificial Intelligence', 'AI'),
    ('Computer Science', 'CS');