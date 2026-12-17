# Handoff: RAG & LLM

The API never talks to a model or the vector index directly. Everything goes through `app/rag/`.
**Out of the box the whole flow already works end-to-end** (upload → index → chat → sources) using a
dev-only hash embedding and an LLM stub — replace those two parts.

```
POST /chat → routers/chat.py → rag.pipeline.answer_question(db, question, dept, history)
                                   ├─ retriever.retrieve()      pgvector cosine search (+ department filter)   [works]
                                   └─ llm.generate_answer()     prompt + model call                             [STUB]
POST /admin/documents → documents.run_ingestion → rag.ingestion.ingest_document()
                                   └─ embeddings.embed_texts()                                                  [dev hash]
```

## RAG teammate — files: `embeddings.py`, `ingestion.py`, `retriever.py`
1. **Real embeddings**: `pip install sentence-transformers`, set `EMBEDDING_PROVIDER=sentence-transformers`
   (default model is multilingual MiniLM, 384 dims, good for Arabic + English). The DB column is
   `vector(384)`: another model = change the dimension in `db/01_schema.sql` AND `EMBEDDING_DIM` in `app/models.py`.
2. **Re-index** every document after changing the model (`POST /admin/documents/{id}/reindex`).
3. Improve chunking (`chunk_text`), OCR for scanned PDFs (they are currently marked `failed`), hybrid search, re-ranking.
4. Tune `RAG_TOP_K`, `RAG_MIN_SCORE`, `CHUNK_SIZE`, `CHUNK_OVERLAP` in `.env`.
5. Optional: answer prerequisite questions from the `courses`/`prerequisites` tables (they're structured data —
   see `GET /courses/{id}`) and pass the result as extra context.

## LLM teammate — file: `llm.py`
1. Implement `_call_llm(messages) -> str` for your provider; set `LLM_PROVIDER=<name>` (anything but `none`).
2. `build_messages()` already builds a grounded prompt (system prompt + chat history + context + question).
   Refine `SYSTEM_PROMPT` (language, tone, "don't invent", citation style).
3. Return plain text. Sources are attached by the pipeline — don't format them inside the answer.

## Contracts you must keep
* `answer_question(db, question, department_code, history) -> RagResult(answer, sources)`; `history` = `[{"role","content"}]`.
* `Source` fields: `document_id, document, page, snippet, score` (the frontend shows `document` + `page`).
* Raise an exception on failure → API answers `502` and the frontend shows a friendly error.
* Department rule: AI students get AI docs + "Both" docs (`department_id IS NULL`); same for CS.
* Functions are synchronous (FastAPI runs them in a thread pool) — fine for blocking SDKs.

## Testing your changes
`pytest -q` covers upload → indexing → chat → sources → department isolation.
Test manually with `/docs` (Authorize with a token from `/auth/login`).
