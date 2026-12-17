from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_user, require_admin
from ..models import Course, Department, Prerequisite, User
from ..schemas import CourseBrief, CourseDetail, CourseIn, CourseOut, DepartmentOut, PrerequisiteIn

router = APIRouter(tags=["Departments & Courses"], dependencies=[Depends(get_current_user)])


def _out(c: Course) -> CourseOut:
    return CourseOut(id=c.id, code=c.code, name=c.name, credit_hours=c.credit_hours, level=c.level, department=c.department.code)


def _get_course(db: Session, course_id: int) -> Course:
    c = db.get(Course, course_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Course not found.")
    return c


def _dept(db: Session, code: str) -> Department:
    d = db.scalar(select(Department).where(Department.code == code.strip().upper()))
    if d is None:
        raise HTTPException(422, f"Unknown department '{code}'.")
    return d


@router.get("/departments", response_model=list[DepartmentOut])
def list_departments(db: Session = Depends(get_db)):
    return db.scalars(select(Department).order_by(Department.name)).all()


@router.get("/courses", response_model=list[CourseOut])
def list_courses(
    department: str | None = Query(None, description="Department code, e.g. AI"),
    level: int | None = Query(None, ge=1),
    search: str | None = Query(None, description="Matches course name or code"),
    db: Session = Depends(get_db),
):
    stmt = select(Course).join(Department).order_by(Course.level, Course.code)
    if department:
        stmt = stmt.where(Department.code == department.strip().upper())
    if level:
        stmt = stmt.where(Course.level == level)
    if search:
        like = f"%{search.strip()}%"
        stmt = stmt.where(Course.name.ilike(like) | Course.code.ilike(like))
    return [_out(c) for c in db.scalars(stmt)]


@router.get("/courses/{course_id}", response_model=CourseDetail)
def get_course(course_id: int, db: Session = Depends(get_db)):
    c = _get_course(db, course_id)
    prereqs = db.scalars(select(Course).join(Prerequisite, Prerequisite.prerequisite_course_id == Course.id)
                         .where(Prerequisite.course_id == c.id).order_by(Course.code)).all()
    required_for = db.scalars(select(Course).join(Prerequisite, Prerequisite.course_id == Course.id)
                              .where(Prerequisite.prerequisite_course_id == c.id).order_by(Course.code)).all()
    return CourseDetail(**_out(c).model_dump(),
                        prerequisites=[CourseBrief.model_validate(p) for p in prereqs],
                        required_for=[CourseBrief.model_validate(p) for p in required_for])


# ---------- admin: manage courses / prerequisites ----------
@router.post("/courses", response_model=CourseOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_admin)])
def create_course(body: CourseIn, db: Session = Depends(get_db)):
    c = Course(name=body.name.strip(), code=body.code.strip().upper(), credit_hours=body.credit_hours,
               level=body.level, department_id=_dept(db, body.department).id)
    db.add(c)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f"Course code '{body.code}' already exists.")
    return _out(c)


@router.put("/courses/{course_id}", response_model=CourseOut, dependencies=[Depends(require_admin)])
def update_course(course_id: int, body: CourseIn, db: Session = Depends(get_db)):
    c = _get_course(db, course_id)
    c.name, c.code = body.name.strip(), body.code.strip().upper()
    c.credit_hours, c.level, c.department_id = body.credit_hours, body.level, _dept(db, body.department).id
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f"Course code '{body.code}' already exists.")
    return _out(c)


@router.delete("/courses/{course_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require_admin)])
def delete_course(course_id: int, db: Session = Depends(get_db)):
    db.delete(_get_course(db, course_id))
    db.commit()


def _creates_cycle(db: Session, course_id: int, prereq_id: int) -> bool:
    """Adding prereq -> course makes a cycle if `course` is already a (transitive) prerequisite of `prereq`."""
    stack, seen = [prereq_id], set()
    while stack:
        cur = stack.pop()
        if cur == course_id:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(db.scalars(select(Prerequisite.prerequisite_course_id).where(Prerequisite.course_id == cur)))
    return False


@router.post("/courses/{course_id}/prerequisites", response_model=CourseDetail, status_code=status.HTTP_201_CREATED,
             dependencies=[Depends(require_admin)])
def add_prerequisite(course_id: int, body: PrerequisiteIn, db: Session = Depends(get_db)):
    _get_course(db, course_id)
    _get_course(db, body.prerequisite_course_id)
    if course_id == body.prerequisite_course_id:
        raise HTTPException(422, "A course cannot be its own prerequisite.")
    if _creates_cycle(db, course_id, body.prerequisite_course_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "This prerequisite would create a circular dependency.")
    db.add(Prerequisite(course_id=course_id, prerequisite_course_id=body.prerequisite_course_id))
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "This prerequisite already exists.")
    return get_course(course_id, db)


@router.delete("/courses/{course_id}/prerequisites/{prerequisite_course_id}", status_code=status.HTTP_204_NO_CONTENT,
               dependencies=[Depends(require_admin)])
def remove_prerequisite(course_id: int, prerequisite_course_id: int, db: Session = Depends(get_db)):
    row = db.scalar(select(Prerequisite).where(Prerequisite.course_id == course_id,
                                               Prerequisite.prerequisite_course_id == prerequisite_course_id))
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Prerequisite not found.")
    db.delete(row)
    db.commit()
