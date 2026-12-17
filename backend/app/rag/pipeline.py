"""Single entry point used by POST /chat.   >>> OWNER: RAG + LLM teammates <<<

Keep the signature and the RagResult shape stable - the API depends on it.
"""
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from .llm import generate_answer
from .retriever import retrieve

NOT_FOUND = "I couldn't find anything about this in the university documents. Please check with the academic office."


@dataclass
class Source:
    document_id: int | None
    document: str
    page: int | None
    snippet: str
    score: float


@dataclass
class RagResult:
    answer: str
    sources: list[Source] = field(default_factory=list)


def answer_question(db: Session, question: str, department_code: str | None, history: list[dict], search: str | None = None) -> RagResult:
    """history: previous turns of this chat as [{"role": "user"|"assistant", "content": str}]."""
    chunks = retrieve(db, search or question, department_code)
    if not chunks:
        return RagResult(answer="لم أجد هذه المعلومة في وثائق الجامعة المتاحة." if any("\u0600" <= ch <= "\u06ff" for ch in question) else NOT_FOUND)

    answer = generate_answer(question, chunks, history, department_code)

    if answer.strip().strip(".") == "NOT_FOUND":
        arabic = any("\u0600" <= ch <= "\u06ff" for ch in question)
        return RagResult(answer="لم أجد هذه المعلومة في وثائق الجامعة المتاحة. يُرجى مراجعة شؤون الطلاب." if arabic else NOT_FOUND)

    seen, sources = set(), []
    for c in chunks:
        key = (c.document_title, c.page_number)
        if key in seen:
            continue
        seen.add(key)
        sources.append(Source(c.document_id, c.document_title, c.page_number, c.content[:200], round(c.score, 4)))
    return RagResult(answer=answer, sources=sources)
