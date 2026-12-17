# Academic Advisor (integrated)

Browser (frontend/) -> POST /api/chat (FastAPI, backend/app) -> backend/rag (hybrid Arabic/English search) -> Supabase pgvector -> LLM

## Run
    cd backend
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env      # set DATABASE_URL and LLM_API_KEY
    uvicorn app.main:app --port 8000
    # second terminal
    cd frontend && python -m http.server 5500             # open http://localhost:5500

LLM key: create one in Google AI Studio and set LLM_API_KEY. For Groq or another OpenAI-compatible API set LLM_PROVIDER=openai, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY.

## Database
Uses the existing `documents` / `document_chunks`. The web app does not change the schema; see the note below.
If the Student Guide is not indexed yet: `python -c "from rag import ingest_pdf; help(ingest_pdf)"`. Do not re-ingest unchanged files.
The older /auth, /chat and /admin routes also need db/02_auth_chat.sql.

## API
- GET /health
- POST /api/chat {"question": "...", "department": "AI"|"CS"} -> {"answer", "sources":[{"document","page","snippet","score"}]}
- Errors: 422 invalid, 429 limit reached, 502/503 LLM unavailable. Interactive docs: /docs

## Tests
WARNING: run tests BEFORE creating backend/.env (or move it away). Both suites can write to whatever DATABASE_URL they find.
    DATABASE_URL=postgresql://...local test db... python -m pytest tests
    python -m pytest rag_tests      # downloads the embedding model
Never point `tests` at production: they write data.

## Verify against your real services (from backend/, after filling .env)
    python scripts/verify_live.py          # read-only: database, model match, retrieval
    python scripts/verify_live.py --llm    # also 3 real LLM calls
Model download: set FASTEMBED_CACHE_PATH=./model_cache in .env and run once while online.
Afterwards `set HF_HUB_OFFLINE=1` (PowerShell: `$env:HF_HUB_OFFLINE=1`) uses the cached copy.

## Sessions and limits
POST /api/chat accepts "session_id" (returned by the previous answer). Context is the last exchange, held in memory
for 30 minutes; run one server process. Limits: 8/min per session, 30/min per IP, 4 concurrent, 8 KB body.
The web app no longer runs schema migrations; apply backend/migrations yourself if columns are missing.
