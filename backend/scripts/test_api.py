import uuid
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_register_and_login():
    email = f"yara_{uuid.uuid4().hex[:8]}@example.com"
    password = "StrongPassword123!"

    reg = client.post(
        "/auth/register",
        json={"name": "Yara Student", "email": email, "password": password},
    )
    assert reg.status_code in (200, 201)

    login = client.post(
        "/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    assert "access_token" in login.json()


def test_me_unauthorized():
    res = client.get("/auth/me")
    assert res.status_code == 401