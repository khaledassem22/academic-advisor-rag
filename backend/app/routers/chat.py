import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database import get_db
from ..deps import get_current_user
from ..models import ChatMessage, ChatSession, Department, User
from ..rag.llm import LLMError
from ..rag.pipeline import answer_question
from ..schemas import ChatIn, ChatOut, MessageOut, SessionDetail, SessionOut, SourceOut

log = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["Chat"])


def _own_session(db: Session, session_id: uuid.UUID, user: User) -> ChatSession:
    session = db.get(ChatSession, session_id)
    if session is None or session.user_id != user.id:  # same error: don't leak other users' ids
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Chat session not found.")
    return session


@router.post("", response_model=ChatOut)
def chat(body: ChatIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Ask a question. Omit `session_id` to start a new conversation; reuse the returned one to continue it."""
    dept = db.scalar(select(Department).where(Department.code == body.department))
    if dept is None:
        codes = ", ".join(db.scalars(select(Department.code).order_by(Department.code)))
        raise HTTPException(422, f"Unknown department '{body.department}'. Use one of: {codes}.")

    session = _own_session(db, body.session_id, user) if body.session_id else None
    history: list[dict] = []
    if session:
        recent = db.scalars(
            select(ChatMessage).where(ChatMessage.session_id == session.id)
            .order_by(ChatMessage.id.desc()).limit(get_settings().history_messages)
        ).all()
        history = [{"role": m.role, "content": m.content} for m in reversed(recent)]

    try:
        result = answer_question(db, body.question, dept.code, history)
    except LLMError:
        db.rollback()
        raise
    except Exception:
        log.exception("RAG pipeline failed")
        db.rollback()
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The advisor service could not generate an answer. Please try again.")

    if session is None:
        session = ChatSession(user_id=user.id, department_id=dept.id, title=body.question[:60])
        db.add(session)
        db.flush()
    sources = [SourceOut(**vars(s)).model_dump() for s in result.sources]
    db.add(ChatMessage(session_id=session.id, role="user", content=body.question, sources=[]))
    reply = ChatMessage(session_id=session.id, role="assistant", content=result.answer, sources=sources)
    db.add(reply)
    session.updated_at = datetime.now(timezone.utc)
    db.commit()
    return ChatOut(session_id=session.id, message_id=reply.id, answer=result.answer, sources=sources)


@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Recent conversations for the sidebar (newest first, max 50)."""
    rows = db.scalars(
        select(ChatSession).where(ChatSession.user_id == user.id).order_by(ChatSession.updated_at.desc()).limit(50)
    ).all()
    return [SessionOut(id=s.id, title=s.title, department=s.department.code if s.department else None,
                       updated_at=s.updated_at) for s in rows]


@router.get("/sessions/{session_id}", response_model=SessionDetail)
def get_session(session_id: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    s = _own_session(db, session_id, user)
    return SessionDetail(
        id=s.id, title=s.title, department=s.department.code if s.department else None, updated_at=s.updated_at,
        messages=[MessageOut.model_validate(m) for m in s.messages],
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: uuid.UUID, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    db.delete(_own_session(db, session_id, user))
    db.commit()
