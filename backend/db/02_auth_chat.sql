-- Additive migration on top of 01_schema.sql (original schema is untouched,
-- except two nullable/defaulted columns on `documents` for ingestion status).

-- ---------- Users (students + admins) ----------
CREATE TABLE IF NOT EXISTS users (
    id             SERIAL PRIMARY KEY,
    name           VARCHAR(120) NOT NULL,
    email          VARCHAR(255) NOT NULL UNIQUE,
    password_hash  VARCHAR(255) NOT NULL,
    role           VARCHAR(20)  NOT NULL DEFAULT 'student'
                   CHECK (role IN ('student', 'admin')),
    created_at     TIMESTAMPTZ  NOT NULL DEFAULT now()
);

-- ---------- Chat history ----------
CREATE TABLE IF NOT EXISTS chat_sessions (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    department_id  INTEGER REFERENCES departments(id) ON DELETE SET NULL,
    title          VARCHAR(200) NOT NULL DEFAULT 'New chat',
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_chat_sessions_user_id ON chat_sessions(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id          SERIAL PRIMARY KEY,
    session_id  UUID NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role        VARCHAR(20) NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    sources     JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_chat_messages_session_id ON chat_messages(session_id, id);

-- ---------- Document ingestion status (used by admin UI "STATUS" column) ----------
ALTER TABLE documents ADD COLUMN IF NOT EXISTS status VARCHAR(20) NOT NULL DEFAULT 'ready'
    CHECK (status IN ('processing', 'ready', 'failed'));
ALTER TABLE documents ADD COLUMN IF NOT EXISTS error TEXT;
