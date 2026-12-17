import time

from .conftest import make_pdf


def wait_ready(client, headers, doc_id, tries=20):
    for _ in range(tries):
        docs = client.get("/admin/documents", headers=headers).json()
        d = next(x for x in docs if x["id"] == doc_id)
        if d["status"] != "processing":
            return d
        time.sleep(0.2)
    raise AssertionError("ingestion timeout")


# ---------- auth ----------
def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_register_login_me(client, student):
    r = client.post("/auth/login", json={"email": student["email"], "password": "secret123"})
    assert r.status_code == 200 and r.json()["user"]["role"] == "student"
    assert "password" not in r.text
    me = client.get("/auth/me", headers=student["headers"])
    assert me.json()["email"] == student["email"]


def test_duplicate_email_and_bad_login(client, student):
    r = client.post("/auth/register", json={"name": "X Y", "email": student["email"].upper(), "password": "secret123"})
    assert r.status_code == 409
    assert client.post("/auth/login", json={"email": student["email"], "password": "wrong"}).status_code == 401


def test_validation_error_detail_is_string(client):
    r = client.post("/auth/register", json={"name": "A", "email": "not-an-email", "password": "1"})
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)


def test_protected_routes_need_token(client):
    assert client.post("/chat", json={"question": "hi"}).status_code == 401
    assert client.get("/admin/documents").status_code == 401


def test_student_cannot_access_admin(client, student):
    assert client.get("/admin/documents", headers=student["headers"]).status_code == 403
    r = client.post("/courses", headers=student["headers"],
                    json={"name": "X", "code": "ZZ1", "credit_hours": 3, "level": 1, "department": "AI"})
    assert r.status_code == 403


# ---------- documents + chat (RAG flow) ----------
def test_upload_rejects_non_pdf(client, admin_headers):
    r = client.post("/admin/documents", headers=admin_headers, data={"department": "AI"},
                    files=[("files", ("fake.pdf", b"not a pdf", "application/pdf"))])
    assert r.status_code == 422
    r = client.post("/admin/documents", headers=admin_headers, files=[("files", ("a.txt", b"hello", "text/plain"))])
    assert r.status_code == 422


def test_upload_chat_with_sources_and_department_filter(client, admin_headers, student):
    ai = client.post("/admin/documents", headers=admin_headers, data={"department": "AI"},
                     files=[("files", ("ai_plan.pdf", make_pdf(["Graduation requires 140 credit hours for Artificial Intelligence students."]), "application/pdf"))])
    assert ai.status_code == 201
    ai_doc = wait_ready(client, admin_headers, ai.json()[0]["id"])
    assert ai_doc["status"] == "ready" and ai_doc["chunk_count"] >= 1 and ai_doc["department"] == "AI"

    cs = client.post("/admin/documents", headers=admin_headers, data={"department": "CS"},
                     files=[("files", ("cs_plan.pdf", make_pdf(["Computer Science graduation requires 136 credit hours."]), "application/pdf"))])
    wait_ready(client, admin_headers, cs.json()[0]["id"])

    r = client.post("/chat", headers=student["headers"],
                    json={"question": "How many credit hours do I need to graduate?", "department": "AI"})
    assert r.status_code == 200, r.text
    body = r.json()
    names = {s["document"] for s in body["sources"]}
    assert "ai_plan.pdf" in names and "cs_plan.pdf" not in names  # CS doc must not leak into AI chat
    assert body["sources"][0]["page"] == 1 and body["answer"]

    # follow-up in the same session + history endpoints
    sid = body["session_id"]
    r2 = client.post("/chat", headers=student["headers"], json={"question": "And the prerequisites?", "department": "AI", "session_id": sid})
    assert r2.status_code == 200 and r2.json()["session_id"] == sid
    detail = client.get(f"/chat/sessions/{sid}", headers=student["headers"]).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
    assert len(client.get("/chat/sessions", headers=student["headers"]).json()) == 1


def test_chat_validation_and_isolation(client, student):
    h = student["headers"]
    assert client.post("/chat", headers=h, json={"question": "   "}).status_code == 422
    assert client.post("/chat", headers=h, json={"question": "hi", "department": "XX"}).status_code == 422
    sid = client.post("/chat", headers=h, json={"question": "hello there", "department": "cs"}).json()["session_id"]
    other = client.post("/auth/register", json={"name": "Other One", "email": f"o{sid[:6]}@test.edu", "password": "secret123"}).json()
    oh = {"Authorization": f"Bearer {other['access_token']}"}
    assert client.get(f"/chat/sessions/{sid}", headers=oh).status_code == 404
    assert client.post("/chat", headers=oh, json={"question": "x y", "session_id": sid}).status_code == 404
    assert client.delete(f"/chat/sessions/{sid}", headers=h).status_code == 204


def test_replace_and_delete_document(client, admin_headers):
    r = client.post("/admin/documents", headers=admin_headers, files=[("files", ("a.pdf", make_pdf(["alpha text"]), "application/pdf"))])
    doc = r.json()[0]
    assert doc["department"] == "Both"
    wait_ready(client, admin_headers, doc["id"])
    r = client.put(f"/admin/documents/{doc['id']}", headers=admin_headers, data={"department": "CS"},
                   files=[("file", ("b.pdf", make_pdf(["beta text"]), "application/pdf"))])
    assert r.status_code == 200 and r.json()["name"] == "b.pdf" and r.json()["department"] == "CS"
    assert wait_ready(client, admin_headers, doc["id"])["status"] == "ready"
    assert client.delete(f"/admin/documents/{doc['id']}", headers=admin_headers).status_code == 204
    assert client.delete(f"/admin/documents/{doc['id']}", headers=admin_headers).status_code == 404


def test_scanned_pdf_marked_failed(client, admin_headers):
    r = client.post("/admin/documents", headers=admin_headers, files=[("files", ("empty.pdf", make_pdf([""]), "application/pdf"))])
    d = wait_ready(client, admin_headers, r.json()[0]["id"])
    assert d["status"] == "failed" and "No extractable text" in d["error"]


# ---------- courses ----------
def test_courses_and_prerequisites(client, admin_headers, student):
    def mk(code, level):
        r = client.post("/courses", headers=admin_headers, json={"name": f"Course {code}", "code": code, "credit_hours": 3, "level": level, "department": "CS"})
        assert r.status_code == 201, r.text
        return r.json()["id"]
    a, b, c = mk("TST101", 1), mk("TST201", 2), mk("TST301", 3)
    assert client.post("/courses", headers=admin_headers, json={"name": "Dup", "code": "TST101", "credit_hours": 3, "level": 1, "department": "CS"}).status_code == 409
    assert client.post(f"/courses/{b}/prerequisites", headers=admin_headers, json={"prerequisite_course_id": a}).status_code == 201
    assert client.post(f"/courses/{c}/prerequisites", headers=admin_headers, json={"prerequisite_course_id": b}).status_code == 201
    assert client.post(f"/courses/{a}/prerequisites", headers=admin_headers, json={"prerequisite_course_id": c}).status_code == 409  # cycle
    assert client.post(f"/courses/{a}/prerequisites", headers=admin_headers, json={"prerequisite_course_id": a}).status_code == 422
    d = client.get(f"/courses/{b}", headers=student["headers"]).json()
    assert [p["code"] for p in d["prerequisites"]] == ["TST101"] and [p["code"] for p in d["required_for"]] == ["TST301"]
    assert any(x["code"] == "TST201" for x in client.get("/courses?department=cs&level=2&search=tst", headers=student["headers"]).json())
    assert {x["code"] for x in client.get("/departments", headers=student["headers"]).json()} == {"AI", "CS"}
    for cid in (c, b, a):
        assert client.delete(f"/courses/{cid}", headers=admin_headers).status_code == 204
