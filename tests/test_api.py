"""API smoke test without a model: health + MPN lookup + log verify."""
import importlib
import pandas as pd
from fastapi.testclient import TestClient

def test_api(tmp_path, monkeypatch):
    monkeypatch.setenv("DOPPEL_DATA", str(tmp_path)); monkeypatch.setenv("DOPPEL_MODELS", str(tmp_path))
    import doppel.config as c; importlib.reload(c)
    pd.DataFrame({"terminal_id": ["T01"], "sap_no": ["1"], "mpn": ["XY-1"], "maker": ["M"]}).to_csv(tmp_path / "terminals.csv", index=False)
    import app.main as m; importlib.reload(m)
    cl = TestClient(m.app)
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
