"""Read-only check of the real database, embedding model and (with --llm) LLM. Run from backend/."""
import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
os.environ["PGOPTIONS"] = "-c default_transaction_read_only=on"
import httpx, numpy as np, psycopg
from app.config import get_settings
from app.database import SessionLocal
from app.rag import llm
from app.rag.retriever import retrieve
from rag.embeddings import embed_texts

s = get_settings(); ok = True
def check(name, passed, info=""):
    global ok; ok &= bool(passed); print("PASS" if passed else "FAIL", name, info)
try:
    with psycopg.connect(s.database_url.replace("+psycopg2", ""), connect_timeout=10) as c:
        q = lambda sql: c.execute(sql).fetchall()
        check("pgvector", q("select 1 from pg_extension where extname='vector'"))
        col = q("select format_type(atttypid,atttypmod) from pg_attribute where attrelid='document_chunks'::regclass and attname='embedding'")[0][0]
        check("vector dimension", col == "vector(384)", col)
        print("chunks per department id (None = shared):", q("select d.department_id, count(*) from document_chunks c join documents d on d.id=c.document_id group by 1"))
        rows = q("select content, embedding::text from document_chunks order by id limit 5")
    new = embed_texts([r[0] for r in rows])
    old = [np.array([float(x) for x in r[1].strip('[]').split(',')]) for r in rows]
    sim = min(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) for a, b in zip(new, old))
    check("model matches stored vectors", sim > 0.98, f"min cosine={sim:.3f}")
    with SessionLocal() as db:
        for dept in ("AI", "CS"):
            for question in ("ما هي متطلبات مادة Deep Learning؟", "How many credit hours are required to graduate?"):
                hits = retrieve(db, question, dept)
                check(f"retrieval {dept}", hits and all(h.page_number for h in hits), [(h.document_title, h.page_number, round(h.score, 2)) for h in hits])
    if "--llm" in sys.argv:
        if s.llm_provider == "gemini":
            r = httpx.get(f"https://generativelanguage.googleapis.com/v1beta/models/{s.llm_model}", headers={"x-goog-api-key": s.llm_api_key}, timeout=20)
            check("model id available", r.status_code == 200, f"{s.llm_model} HTTP {r.status_code}")
        with SessionLocal() as db:
            for question in ("ما هي متطلبات مادة Deep Learning؟", "What are the prerequisites for Deep Learning?", "What is the price of a cafeteria lunch?"):
                print("\nQ:", question, "\nA:", llm.generate_answer(question, retrieve(db, question, "AI"), [], "AI"))
        print("usage (measured):", llm.usage)
except Exception as e:
    check("run", False, type(e).__name__ + (f": {e}" if isinstance(e, llm.LLMError) else ""))
sys.exit(0 if ok else 1)
