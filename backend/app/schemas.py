import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


# ---------- Auth ----------
class RegisterIn(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)

    @field_validator("name")
    @classmethod
    def strip_name(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("Name must be at least 2 characters.")
        return v


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    email: str
    role: Literal["student", "admin"]


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ---------- Departments / courses ----------
class DepartmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    code: str


class CourseBrief(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    code: str
    name: str


class CourseOut(BaseModel):
    id: int
    code: str
    name: str
    credit_hours: int
    level: int
    department: str  # department code


class CourseDetail(CourseOut):
    prerequisites: list[CourseBrief] = []
    required_for: list[CourseBrief] = []


class CourseIn(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    code: str = Field(min_length=2, max_length=20)
    credit_hours: int = Field(gt=0, le=12)
    level: int = Field(ge=1, le=8)
    department: str = Field(description="Department code, e.g. AI or CS")


class PrerequisiteIn(BaseModel):
    prerequisite_course_id: int


# ---------- Chat ----------
class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    department: str = Field(default="AI", description="Department code: AI or CS")
    session_id: uuid.UUID | None = None

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Question must not be empty.")
        return v

    @field_validator("department")
    @classmethod
    def upper_dept(cls, v: str) -> str:
        return v.strip().upper()


class SourceOut(BaseModel):
    document_id: int | None = None
    document: str
    page: int | None = None
    snippet: str | None = None
    score: float | None = None


class ChatOut(BaseModel):
    session_id: uuid.UUID
    message_id: int
    answer: str
    sources: list[SourceOut] = []


class SessionOut(BaseModel):
    id: uuid.UUID
    title: str
    department: str | None
    updated_at: datetime


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    role: Literal["user", "assistant"]
    content: str
    sources: list[SourceOut] = []
    created_at: datetime


class SessionDetail(SessionOut):
    messages: list[MessageOut]


# ---------- Documents (admin) ----------
class DocumentOut(BaseModel):
    id: int
    name: str
    department: Literal["AI", "CS", "Both"] | str
    added: str  # YYYY-MM-DD, shown directly by the admin table
    created_at: datetime
    status: Literal["processing", "ready", "failed"]
    chunk_count: int
    error: str | None = None
