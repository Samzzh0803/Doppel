"""API smoke test without a model: health + MPN lookup + log verify."""
import importlib
import pandas as pd
from fastapi.testclient import TestClient

def admin_client(m, tmp_path, monkeypatch):
    import secrets
    from doppel.auth import Auth, set_password

    auth = Auth(tmp_path / "users.json")
    monkeypatch.setattr(m, "AUTH", auth)
    password = secrets.token_urlsafe()
    set_password(auth.path, "admin", "admin", password)
    client = TestClient(m.app)
    assert client.post("/api/login", json={"username": "admin", "password": password}).status_code == 200
    return client


def test_api(tmp_path, monkeypatch):
    monkeypatch.setenv("DOPPEL_DATA", str(tmp_path)); monkeypatch.setenv("DOPPEL_MODELS", str(tmp_path))
    import doppel.config as c; importlib.reload(c)
    pd.DataFrame({"terminal_id": ["T01"], "sap_no": ["1"], "mpn": ["XY-1"], "maker": ["M"]}).to_csv(tmp_path / "terminals.csv", index=False)
    import app.main as m; importlib.reload(m)
    cl = admin_client(m, tmp_path, monkeypatch)
    h = cl.get("/health").json()
    assert h["index_loaded"] is False and h["terminal_list_loaded"] is True
    r = cl.get("/api/mpn", params={"mpn": "xy1"}).json()
    assert r["kind"] == "in_stock" and r["reference"].startswith("DPL-")
    assert cl.post("/api/identify", files={"photo": ("a.jpg", b"x")}).status_code == 503
    assert cl.get("/api/log/verify").json()["ok"] is True
    assert cl.get("/").status_code == 200
    assert cl.get("/api/thumb/T01/P1").status_code == 404          # no photo yet
    assert cl.get("/api/thumb/..%2Fsecret/P1").status_code == 404   # path tricks rejected
    assert cl.get("/api/terminals").json()[0]["terminal_id"] == "T01"


def test_demo_flow(tmp_path, monkeypatch):
    import io

    import cv2
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    import app.main as m
    from doppel import measure
    from doppel.decision_log import DecisionLog
    from doppel.index import LibraryIndex

    log = DecisionLog(tmp_path / "checks.jsonl")
    monkeypatch.setattr(m, "LOG", log)
    ids = np.array(["T01", "T02", "T03", "T05"])
    idx = LibraryIndex(np.eye(4), ids, threshold=0.0, library_version=7)
    monkeypatch.setattr(m, "get_index", lambda: idx)
    df = pd.DataFrame({"terminal_id": ids, "mpn": ["XY-1 / ZZ-2", "XX OR ZZ-2", "FOR", "001"]})
    held = pd.DataFrame({"terminal_id": ["T04"], "mpn": ["HOLD"]})
    monkeypatch.setattr(m, "load_terminals", lambda: pd.concat([df, held], ignore_index=True))
    client = admin_client(m, tmp_path, monkeypatch)
    lookup = client.get("/api/mpn", params={"mpn": "HOLD"}).json()
    assert lookup["matches"][0]["terminal_id"] == "T04"
    assert client.get("/api/thumb/T04/P1").status_code == 404
    image = io.BytesIO()
    Image.new("RGB", (50, 50)).save(image, "PNG")
    files = {"photo": ("a.png", image.getvalue())}
    rect = measure.Rectified(np.full((1500, 1500, 3), 255, np.uint8), [0, 1, 2, 3], 0, 10)
    monkeypatch.setattr(measure, "rectify", lambda _: rect)
    monkeypatch.setattr(m, "get_embedder", lambda: None)
    empty = client.post("/api/identify", files=files)
    assert empty.status_code == 422 and empty.json()["detail"] == "No part found on the mat: retake"
    rect.image[1209:1250, 250:295] = 0
    assert client.post("/api/identify", files=files).status_code == 422
    before = log.path.read_bytes()
    unreadable = client.post("/api/identify", files={"photo": ("broken.jpg", b"invalid")})
    assert unreadable.status_code == 422 and "Unreadable photo" in unreadable.json()["detail"]
    rect.image[500:1000, 500:1000] = (60, 90, 130)
    blocked = client.post("/api/identify", files=files)
    assert blocked.status_code == 422 and "No terminal detected" in blocked.json()["detail"]
    rect.image[500:1000, 500:1000] = 255
    rect.image[700:750, 600:800] = 0
    sharp = rect.image.copy()
    rect.image = cv2.GaussianBlur(sharp, (51, 51), 8)
    blurred = client.post("/api/identify", files=files)
    assert blurred.status_code == 422 and "blurry" in blurred.json()["detail"]
    assert log.path.read_bytes() == before
    rect.image = sharp
    monkeypatch.setattr(m, "get_embedder", lambda: SimpleNamespace(embed=lambda _: {idx.variant: np.eye(4)[:1]}))
    for action in ("confirm", "reject", "escalate", "no_match"):
        result = client.post("/api/identify", files=files).json()
        assert result["next_view"] is None and result["library_version"] == 7
        assert result["decision"] == "advisory" and len(result["candidates"]) == 3
        body = {"action": action, "check_reference": result["reference"]}
        if action == "confirm":
            assert client.post("/api/decision", json=dict(body, terminal_id="T99")).status_code == 422
            body["terminal_id"] = result["candidates"][1]["terminal_id"]
        decision = client.post("/api/decision", json=body).json()
        assert log.check(decision["reference"])["library_version"] == 7
        assert log.check(decision["reference"])["action"] == action
        if action == "no_match":
            assert decision["message"] == (
                "Not found in Doppel's library (4 of ~3,000 terminals enrolled). "
                "This is not a stock check: try MPN lookup or ask the warehouse before buying."
            )
            assert log.check(decision["reference"])["message"] == decision["message"]
        before = log.path.read_bytes()
        second = {"check_reference": result["reference"], "action": "reject"}
        assert client.post("/api/decision", json=second).status_code == 422
        assert log.path.read_bytes() == before
        correction = {"original_reference": decision["reference"], "note": "Correct condition to loose"}
        ref = client.post("/api/correction", json=correction).json()["reference"]
        assert log.check(ref)["original_reference"] == decision["reference"]
        assert log.check(ref)["check_reference"] == result["reference"]
        assert log.path.read_bytes().startswith(before)
        assert client.post("/api/decision", json=second).status_code == 422
    for query in ("ZZ2 / FOR", "ZZ2 or FOR"):
        pair = client.get("/api/mpn", params={"mpn": query}).json()
        assert [len(c["matches"]) for c in pair["checks"]] == [2, 1]
        assert log.check(pair["reference"])["library_version"] == 7
        assert log.check(pair["reference"])["result"]["numbers"] == ["ZZ2", "FOR"]
    assert log.verify() == (True, None)
    assert {entry["actor"] for entry in log._entries()} == {"admin"}

    import secrets
    from doppel.auth import set_password

    for username, role in [("viewer1", "user"), ("engineer1", "pd_engineer")]:
        password = secrets.token_urlsafe()
        set_password(m.AUTH.path, username, role, password)
        assert client.post("/api/login", json={"username": username, "password": password}).status_code == 200
        if role == "user":
            result = client.post("/api/identify", files=files).json()
            assert log._entries()[-1]["actor"] == username
            assert client.get("/api/mpn", params={"mpn": "XY1"}).status_code == 200
            assert log._entries()[-1]["actor"] == username
        else:
            body = {"check_reference": result["reference"], "action": "reject"}
            assert client.post("/api/decision", json=body).status_code == 200
            assert log._entries()[-1]["actor"] == username
    assert log.verify() == (True, None)


def test_next_view_serialization():
    from doppel.library import NextView, View

    view = NextView(view_code=View.CRIMP, reference_photo_id="sample", instruction_text="Wire end toward you")
    assert view.model_dump(mode="json") == {"view_code": "crimp_end", "reference_photo_id": "sample",
                                            "instruction_text": "Wire end toward you"}
