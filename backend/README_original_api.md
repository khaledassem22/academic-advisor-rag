# Academic Advisor — Backend API (FastAPI)

FastAPI + PostgreSQL/pgvector. Auth (JWT), chat, admin document management, courses/prerequisites,
and a ready-to-extend RAG pipeline. Interactive docs: **http://localhost:8000/docs**

## Run (Docker — easiest)
```bash
cp .env.example .env          # edit JWT_SECRET and ADMIN_* first
docker compose up --build
```
DB tables are created automatically from `db/01_schema.sql` + `db/02_auth_chat.sql` on first start.

## Run (local)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
psql -U postgres -c "CREATE DATABASE academic_advisor"
psql -U postgres -d academic_advisor -f db/01_schema.sql -f db/02_auth_chat.sql
uvicorn app.main:app --reload
```
PostgreSQL needs the `pgvector` extension installed.

## Frontend
`frontend_patched/app.js` replaces the one in the frontend folder (API base URL, role taken from the
server, real admin upload/list/delete). Serve the frontend with `python -m http.server 5500`
(`5500` is already allowed by CORS in `.env.example`).

## Tests
```bash
pytest -q        # needs a DB with both SQL files applied (uses DATABASE_URL)
```

## API summary
| Method | Path | Access | Notes |
|---|---|---|---|
| POST | `/auth/register` | public | creates a **student**, returns `{access_token, user}` |
| POST | `/auth/login` | public | student + admin; check `user.role` |
| GET | `/auth/me` | user | |
| POST | `/chat` | user | `{question, department: "AI"\|"CS", session_id?}` → `{session_id, answer, sources[{document,page,...}]}` |
| GET | `/chat/sessions` · `/chat/sessions/{id}` · DELETE | user | own conversations only |
| GET | `/departments`, `/courses`, `/courses/{id}` | user | filters: `department`, `level`, `search` |
| POST/PUT/DELETE | `/courses`, `/courses/{id}/prerequisites…` | admin | cycle detection |
| GET | `/admin/documents` | admin | `{id,name,department,added,status,chunk_count,error}` |
| POST | `/admin/documents` | admin | multipart: `files[]`, `department` (AI/CS/Both) |
| PUT | `/admin/documents/{id}` | admin | replace file and/or change department |
| POST | `/admin/documents/{id}/reindex` | admin | |
| DELETE | `/admin/documents/{id}` | admin | removes row, chunks and file |

Errors always look like `{"detail": "readable message"}` (what the frontend displays).
Auth header: `Authorization: Bearer <token>`.

## Design notes
* **New tables** (in `02_auth_chat.sql`): `users`, `chat_sessions`, `chat_messages`; plus `status`/`error`
  columns on `documents` (indexing state shown in the admin table). Nothing else in your schema changed.
* "Both" departments = `documents.department_id IS NULL`.
* Admins cannot self-register: the first admin is created from `ADMIN_EMAIL`/`ADMIN_PASSWORD` on startup.
* Indexing runs as a background task so uploads return immediately.

## Handoff to RAG / LLM teammates
See **docs/RAG_LLM_HANDOFF.md**.
