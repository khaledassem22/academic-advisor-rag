import re
import threading
import time
import uuid
from collections import OrderedDict, deque
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from ..database import get_db
from ..rag.pipeline import answer_question
from ..schemas import SourceOut

router = APIRouter(prefix="/api", tags=["Public chat"])


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    department: Literal["AI", "CS"]
    session_id: str | None = Field(default=None, max_length=36)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("Question must not be empty.")
        return v.strip()


class Answer(BaseModel):
    answer: str
    session_id: str
    sources: list[SourceOut] = []


# In memory only (single server process); nothing is written to the database.
SESSIONS: OrderedDict = OrderedDict()  # id -> {"dept", "history", "seen"}
HITS: dict[str, deque] = {}
BUSY: set[str] = set()
LOCK = threading.Lock()
SLOTS = threading.BoundedSemaphore(4)
TTL, MAX_SESSIONS, SESSION_PER_MIN, IP_PER_MIN = 1800, 500, 8, 30
FOLLOW_UP = re.compile(r"\b(it|its|this|that|these|those|they|them)\b|هذا|هذه|ذلك|تلك|المادة|المقرر|(ها|هم)(?=\W|$)", re.I)


def _limit(key: str, maximum: int, now: float):
    q = HITS.setdefault(key, deque())
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= maximum:
        raise HTTPException(429, "Too many questions. Please wait a minute.", {"Retry-After": "60"})
    q.append(now)


@router.post("/chat", response_model=Answer)
def ask(body: Question, request: Request, db: Session = Depends(get_db)):
    now = time.monotonic()
    with LOCK:
        for k in [k for k, v in SESSIONS.items() if now - v["seen"] > TTL]:
            del SESSIONS[k]
        for k in [k for k, q in HITS.items() if not q or now - q[-1] > 60]:
            del HITS[k]
        sid = body.session_id if body.session_id in SESSIONS else str(uuid.uuid4())
        _limit("ip:" + (request.client.host if request.client else "?"), IP_PER_MIN, now)
        _limit("s:" + sid, SESSION_PER_MIN, now)
        if sid in BUSY:
            raise HTTPException(409, "Your previous question is still being answered.")
        if not SLOTS.acquire(blocking=False):
            raise HTTPException(503, "The advisor is busy. Please try again shortly.")
        BUSY.add(sid)
        state = SESSIONS.get(sid)
        history = state["history"] if state and state["dept"] == body.department else []
    try:
        search = body.question
        if history and (len(search.split()) <= 4 or FOLLOW_UP.search(search)):
            search = f"{history[-2]['content']} {search}"  # no extra LLM call
        r = answer_question(db, body.question, body.department, history, search)
        turn = [{"role": "user", "content": search[-500:]}, {"role": "assistant", "content": r.answer[:600]}]
        with LOCK:
            SESSIONS[sid] = {"dept": body.department, "history": turn, "seen": time.monotonic()}
            while len(SESSIONS) > MAX_SESSIONS:
                SESSIONS.popitem(last=False)
        return Answer(answer=r.answer, session_id=sid, sources=[SourceOut(**vars(x)) for x in r.sources])
    finally:
        with LOCK:
            BUSY.discard(sid)
        SLOTS.release()
