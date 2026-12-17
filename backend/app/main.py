import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, text

from .config import get_settings
from .database import SessionLocal
from .errors import register_error_handlers
from .models import User
from .routers import api, auth, chat, courses, documents
from .security import hash_password

log = logging.getLogger("academic_advisor")


def seed_admin() -> None:
    s = get_settings()
    if not (s.admin_email and s.admin_password):
        return
    with SessionLocal() as db:
        email = s.admin_email.lower()
        if db.scalar(select(User).where(User.email == email)) is None:
            db.add(User(name=s.admin_name, email=email, password_hash=hash_password(s.admin_password), role="admin"))
            db.commit()
            log.info("Created admin account %s", email)


@asynccontextmanager
async def lifespan(_: FastAPI):
    Path(get_settings().upload_dir).mkdir(parents=True, exist_ok=True)
    seed_admin()
    yield


app = FastAPI(
    title="Academic Advisor API",
    version="1.0.0",
    description="Backend for the Academic Advisor RAG chatbot (students, admin documents, chat).",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_error_handlers(app)


@app.middleware("http")
async def limit_body(request, call_next):
    if request.method == "POST" and request.url.path == "/api/chat":
        size = request.headers.get("content-length", "")
        if not size.isdigit() or int(size) > 8192:
            return JSONResponse({"detail": "Request is too large."}, status_code=413)
    return await call_next(request)

app.include_router(api.router)
app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(courses.router)
app.include_router(documents.router)


@app.get("/health", tags=["System"])
def health():
    with SessionLocal() as db:
        db.execute(text("SELECT 1"))
    return {"status": "ok"}
