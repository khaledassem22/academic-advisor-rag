import logging
import os
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database import SessionLocal, get_db
from ..deps import require_admin
from ..models import Department, Document, DocumentChunk, User
from ..rag.ingestion import ingest_document
from ..schemas import DocumentOut

log = logging.getLogger(__name__)
router = APIRouter(prefix="/admin/documents", tags=["Admin · Documents"], dependencies=[Depends(require_admin)])


# ---------- helpers ----------
def _dept_id(db: Session, value: str | None) -> int | None:
    """'AI' / 'CS' -> department id.  'Both' (or empty) -> None (visible to every department)."""
    if value is None or value.strip().lower() in ("", "both", "all"):
        return None
    dept = db.scalar(select(Department).where(Department.code == value.strip().upper()))
    if dept is None:
        raise HTTPException(422, f"Unknown department '{value}'. Use AI, CS or Both.")
    return dept.id


def _to_out(doc: Document, chunk_count: int) -> DocumentOut:
    return DocumentOut(
        id=doc.id, name=doc.title, department=doc.department.code if doc.department else "Both",
        added=doc.created_at.strftime("%Y-%m-%d"), created_at=doc.created_at,
        status=doc.status, chunk_count=chunk_count, error=doc.error,
    )


def _count(db: Session, doc_id: int) -> int:
    return db.scalar(select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == doc_id)) or 0


async def _save_pdf(file: UploadFile) -> tuple[str, str]:
    """Validates and stores the PDF. Returns (stored_path, display_title)."""
    s = get_settings()
    name = os.path.basename(file.filename or "document.pdf")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(422, f"'{name}': only PDF files are accepted.")
    data = await file.read()
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"'{name}' is larger than {s.max_upload_mb} MB.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(422, f"'{name}' is not a valid PDF file.")
    folder = Path(s.upload_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.pdf"
    path.write_bytes(data)
    return str(path), name[:255]


def _remove_file(path: str) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        log.warning("Could not delete %s", path)


def run_ingestion(document_id: int) -> None:
    """Background task: owns its own DB session (the request's session is closed by then)."""
    db = SessionLocal()
    try:
        doc = db.get(Document, document_id)
        if doc is None:
            return
        try:
            ingest_document(db, doc)
            doc.status, doc.error = "ready", None
        except Exception as exc:
            log.exception("Ingestion failed for document %s", document_id)
            db.rollback()
            doc = db.get(Document, document_id)
            if doc is None:
                return
            doc.status, doc.error = "failed", str(exc)[:500]
        db.commit()
    finally:
        db.close()


# ---------- endpoints ----------
@router.get("", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    rows = db.execute(
        select(Document, func.count(DocumentChunk.id))
        .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
        .group_by(Document.id).order_by(Document.created_at.desc())
    ).all()
    return [_to_out(d, n) for d, n in rows]


@router.post("", response_model=list[DocumentOut], status_code=status.HTTP_201_CREATED)
async def upload_documents(
    background: BackgroundTasks,
    files: list[UploadFile] = File(..., description="One or more PDF files"),
    department: str = Form("Both", description="AI, CS or Both"),
    category: str | None = Form(None),
    db: Session = Depends(get_db),
):
    """Stores the PDFs, then indexes them in the background (status: processing -> ready | failed)."""
    dept_id = _dept_id(db, department)
    saved = [await _save_pdf(f) for f in files]  # validate everything before writing to the DB
    docs = [Document(title=t, file_path=p, department_id=dept_id, category=category, status="processing") for p, t in saved]
    db.add_all(docs)
    db.commit()
    for d in docs:
        background.add_task(run_ingestion, d.id)
    return [_to_out(d, 0) for d in docs]


@router.put("/{document_id}", response_model=DocumentOut)
async def replace_document(
    document_id: int,
    background: BackgroundTasks,
    file: UploadFile | None = File(None, description="New PDF (optional)"),
    department: str | None = Form(None, description="AI, CS or Both (optional)"),
    db: Session = Depends(get_db),
):
    """Replace the PDF and/or change the department. A new file triggers re-indexing."""
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    if department is not None:
        doc.department_id = _dept_id(db, department)
    old_path = None
    if file is not None:
        new_path, title = await _save_pdf(file)
        old_path, doc.file_path, doc.title = doc.file_path, new_path, title
        doc.status, doc.error = "processing", None
        db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
    db.commit()
    if old_path:
        _remove_file(old_path)
        background.add_task(run_ingestion, doc.id)
    return _to_out(doc, _count(db, doc.id))


@router.post("/{document_id}/reindex", response_model=DocumentOut)
def reindex_document(document_id: int, background: BackgroundTasks, db: Session = Depends(get_db)):
    """Re-run chunking + embedding (use after changing the embedding model or ingestion logic)."""
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    doc.status, doc.error = "processing", None
    db.commit()
    background.add_task(run_ingestion, doc.id)
    return _to_out(doc, _count(db, doc.id))


@router.get("/{document_id}/file")
def download_document(document_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if doc is None or not Path(doc.file_path).exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document file not found.")
    return FileResponse(doc.file_path, media_type="application/pdf", filename=doc.title)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    path = doc.file_path
    db.delete(doc)  # chunks are removed by ON DELETE CASCADE
    db.commit()
    _remove_file(path)
