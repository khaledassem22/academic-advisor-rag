"""Integration tests: need a PostgreSQL+pgvector DB with db/01_schema.sql and db/02_auth_chat.sql applied.
Run:  DATABASE_URL=postgresql+psycopg2://... pytest -q
"""
import io
import os
import uuid

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas
from sqlalchemy import text

os.environ.setdefault("ADMIN_EMAIL", "admin@test.edu")
os.environ.setdefault("ADMIN_PASSWORD", "AdminPass123")
os.environ.setdefault("UPLOAD_DIR", "/tmp/aa_test_uploads")
os.environ.setdefault("EMBEDDING_PROVIDER", "hash")
os.environ.setdefault("LLM_PROVIDER", "none")

from app.database import SessionLocal  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # runs lifespan -> seeds admin
        yield c
    with SessionLocal() as db:
        db.execute(text("DELETE FROM documents"))
        db.execute(text("DELETE FROM users WHERE email LIKE '%@test.edu'"))
        db.commit()


@pytest.fixture(scope="session")
def admin_headers(client):
    r = client.post("/auth/login", json={"email": "admin@test.edu", "password": "AdminPass123"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def student(client):
    email = f"s{uuid.uuid4().hex[:8]}@test.edu"
    r = client.post("/auth/register", json={"name": "Test Student", "email": email, "password": "secret123"})
    assert r.status_code == 201, r.text
    return {"email": email, "headers": {"Authorization": f"Bearer {r.json()['access_token']}"}}


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text_ in pages:
        c.drawString(72, 750, text_)
        c.showPage()
    c.save()
    return buf.getvalue()
