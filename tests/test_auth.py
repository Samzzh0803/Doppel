"""FR-1 and FR-9. All credentials are ephemeral and generated locally."""

import json
import secrets

import pytest
from fastapi.testclient import TestClient

from doppel import auth
from doppel.decision_log import DecisionLog


@pytest.fixture
def demo(tmp_path, monkeypatch):
    import app.main as m

    store = auth.Auth(tmp_path / "users.json")
    log = DecisionLog(tmp_path / "checks.jsonl")
    monkeypatch.setattr(m, "get_index", lambda: None)
    monkeypatch.setattr(m, "terminals_df", lambda: None)
    monkeypatch.setattr(m, "AUTH", store)
    monkeypatch.setattr(m, "LOG", log)
    return TestClient(m.app), store, log


def create(store, role):
    password = secrets.token_urlsafe()
    auth.set_password(store.path, role, role, password)
    assert password not in store.path.read_text()
    return {"username": role, "password": password}


def test_public_surface(demo):
    client, _, log = demo
    for method, path in [*auth.ACCESS, ("GET", "/api/thumb/T01/P1"), ("GET", "/docs"),
                         ("GET", "/openapi.json"), ("POST", "/api/future")]:
        assert client.request(method, path).status_code == 401
    assert client.get("/").status_code == client.get("/static/index.html").status_code == 200
    assert not log.path.exists()


@pytest.mark.parametrize("role", auth.ROLES)
def test_roles_and_logout(demo, role):
    client, store, log = demo
    credentials = create(store, role)
    result = client.post("/api/login", json=credentials)
    assert result.json() == {"username": role, "role": role}
    cookie = result.headers["set-cookie"].lower()
    assert all(flag in cookie for flag in ("httponly", "samesite=strict", "max-age=43200"))
    saved = dict(client.cookies)
    assert client.get("/api/session").json() == result.json()
    assert client.get("/api/mpn", params={"mpn": "XY"}).status_code == 503
    assert client.get("/api/log/verify").status_code == 200
    assert client.get("/api/thumb/T999/P1").status_code == 404
    assert client.post("/api/identify").status_code == 422
    assert client.get("/api/mpn").status_code == 422
    assert client.get("/api/terminals").status_code == 200
    ref = log.append(role, {"type": "identify", "library_version": 1})["payload"]["reference"]
    response = client.post("/api/decision", json={"check_reference": ref, "action": "reject"})
    assert response.status_code == (403 if role == "user" else 200)
    assert client.post("/api/correction").status_code == (422 if role == "admin" else 403)
    assert client.post("/api/future").status_code == (404 if role == "admin" else 403)
    assert log._entries()[-1]["actor"] == role
    assert len(log._entries()) == (1 if role == "user" else 2)
    assert client.post("/api/logout").status_code == 200
    client.cookies.update(saved)
    assert client.get("/api/session").status_code == 401


def test_lockout_and_expiry(demo, monkeypatch):
    client, store, _ = demo
    creds = create(store, "user")
    now = 1000
    from types import SimpleNamespace
    monkeypatch.setattr(auth, "time", SimpleNamespace(monotonic=lambda: now))
    for body in [None, [], {"username": "unknown"}, *[dict(creds, password=secrets.token_urlsafe()) for _ in range(5)]]:
        response = client.post("/api/login", json=body)
        assert response.status_code == 401 and response.json() == {"detail": "Wrong username or password"}
    now += 299
    assert client.post("/api/login", json=creds).status_code == 401
    now += 1
    assert client.post("/api/login", json=creds).status_code == 200
    assert auth.Auth(store.path).identity(client.cookies["doppel_session"]) is None
    now += 43200
    assert client.get("/api/session").status_code == 401


def test_salts_and_change_invalidate_session(demo):
    client, store, _ = demo
    creds = create(store, "user")
    assert client.post("/api/login", json=creds).status_code == 200
    old = json.loads(store.path.read_text())["user"]
    auth.set_password(store.path, "user", "user", creds["password"])
    new = json.loads(store.path.read_text())["user"]
    assert old["salt"] != new["salt"] and old["hash"] != new["hash"]
    assert client.get("/api/session").status_code == 401


@pytest.mark.parametrize("role", auth.ROLES)
def test_check_history(demo, role):
    client, store, log = demo
    client.post("/api/login", json=create(store, role))
    recent = "/api/log/recent"
    lookup = "/api/log/check?reference="
    entry = log.append("user", {"type": "identify", "library_version": 1, "enrolled_count": 1,
                                "candidates": [{"terminal_id": "T01", "score": 0.8, "sap_no": "1001"}]})
    ref = entry["payload"]["reference"]
    if role != "pd_engineer":
        assert client.get(lookup + ref).status_code == 403
    if role == "user":
        assert client.get(recent).status_code == 403
        return
    assert client.get(recent).json() == [{"reference": ref, "time": entry["t"],
                                          "action": None, "sap_no": None}]
    if role == "pd_engineer":
        assert client.get(lookup + "unknown").status_code == 404
        assert client.get(lookup + ref).json() == {
            "reference": ref, "enrolled_count": 1, "next_view": None,
            "candidates": [{"terminal_id": "T01", "sap_no": "1001"}]}
    assert client.post("/api/decision", json={"check_reference": ref, "action": "confirm",
                                               "terminal_id": "T01"}).status_code == 200
    if role == "pd_engineer":
        assert client.get(lookup + ref).status_code == 409
    assert client.get(recent).json() == [{"reference": ref, "time": entry["t"],
                                          "action": "confirm", "sap_no": "1001"}]
    assert log.check(ref)["candidates"][0]["score"] == 0.8


def test_recent_photo_checks_are_bounded_and_newest_first(demo):
    client, store, log = demo
    client.post("/api/login", json=create(store, "admin"))
    assert client.get("/api/log/recent").json() == []
    refs = [log.append("user", {"type": "identify", "candidates": []})["payload"]["reference"]
            for _ in range(6)]
    log.append("user", {"type": "mpn_lookup", "query": "XY-1"})
    response = client.get("/api/log/recent")
    assert response.headers["cache-control"] == "no-store"
    assert [row["reference"] for row in response.json()] == list(reversed(refs[-5:]))


def test_reopen_without_candidates(demo):
    client, store, log = demo
    client.post("/api/login", json=create(store, "pd_engineer"))
    check = log.append("user", {"type": "identify", "enrolled_count": 1, "candidates": []})
    response = client.get("/api/log/check", params={"reference": check["payload"]["reference"]})
    assert response.status_code == 409
    assert "Repeat the photo check" in response.json()["detail"]


def test_public_page_copy(demo):
    client, _, _ = demo
    page = client.get("/").text
    assert "The photo is sent to the Doppel server on the team laptop." in page
    assert "Check that the Doppel server is running, then try again." in page
    for stale in ("same Wi-Fi", "on this network", "[Team member", "Kaavish [year]", "1996"):
        assert stale not in page
