"""Doppel web API + phone-friendly page (Phase 1).

Run:  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
      then open http://localhost:8000 (or http://<laptop-ip>:8000 from a phone on the same Wi-Fi)

Endpoints
  GET  /health                 status, whether index/model/terminal list are loaded
  GET  /api/terminals          terminal list (only fields the UI needs)
  GET  /api/mpn?mpn=&maker=    MPN lookup (FR-7.5/7.6), logged
  POST /api/identify           photo upload -> require mat markers -> embed -> top-3, logged
  POST /api/decision           user records a final outcome (FR-6.8/9, FR-8), logged
  POST /api/correction         append a note citing the original decision (FR-9)
  GET  /api/log/recent         latest five photo checks (FR-9)
  GET  /api/log/check          reopen pending photo check by reference (FR-6)
  GET  /api/log/verify         hash-chain check (NFR-D3)
  GET  /api/thumb/{tid}/{pass} library photo of a terminal (tight crop of the rectified view), for the UI
Phase 1 shortcuts: local sessions (FR-1), JSONL log instead of PostgreSQL, numpy index.
"""
from __future__ import annotations

import base64
import io
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel.auth import PUBLIC, TTL, Auth, allowed
from doppel import config  # noqa: E402
from doppel.data import load_terminals  # noqa: E402
from doppel.decision_log import AlreadyDecided, DecisionLog  # noqa: E402
from doppel.index import LibraryIndex  # noqa: E402
from doppel.library import HOLDS, NextView, coverage
from doppel.mpn import lookup  # noqa: E402

app = FastAPI(title="Doppel")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")
INDEX_PATH = config.MODELS_DIR / "index.npz"
LOG = DecisionLog(config.DATA_DIR / "decision_log.jsonl",
                  config.DATA_DIR / "archive/session1/decision_log.jsonl")


AUTH = Auth(config.DATA_DIR / "users.json")
COOKIE = "doppel_session"


@app.middleware("http")
async def require_login(request: Request, call_next):
    path = request.scope["path"]
    if (request.method, path) in PUBLIC or path.startswith("/static/"):
        return await call_next(request)
    identity = AUTH.identity(request.cookies.get(COOKIE, ""))
    if not identity:
        return JSONResponse({"detail": "Login required"}, status_code=401)
    if not allowed(request.method, path, identity["role"]):
        return JSONResponse({"detail": "Forbidden"}, status_code=403)
    request.state.identity = identity
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/api/login")
async def login(request: Request, response: Response):
    # Avoid validation errors echoing credentials.
    try:
        credentials = await request.json()
    except ValueError:
        credentials = None
    if not isinstance(credentials, dict):
        raise HTTPException(401, "Wrong username or password")
    username = credentials.get("username")
    password = credentials.get("password")
    token = None
    if isinstance(username, str) and isinstance(password, str):
        token = await run_in_threadpool(AUTH.login, username, password)
    if not token:
        raise HTTPException(401, "Wrong username or password")
    AUTH.logout(request.cookies.get(COOKIE, ""))
    response.set_cookie(COOKIE, token, max_age=TTL, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
    response.headers["Cache-Control"] = "no-store"
    return AUTH.identity(token)


@app.get("/api/session")
def session(request: Request):
    return request.state.identity


@app.post("/api/logout")
def logout(request: Request, response: Response):
    AUTH.logout(request.cookies[COOKIE])
    response.delete_cookie(COOKIE, httponly=True, samesite="strict")
    return {"ok": True}


@lru_cache(maxsize=1)
def get_index() -> LibraryIndex | None:
    if not INDEX_PATH.exists():
        return None
    idx = LibraryIndex.load(INDEX_PATH)
    if not idx.library_version or not idx.photos or HOLDS.intersection(idx.terminals):
        return None
    return idx


@lru_cache(maxsize=1)
def get_embedder():
    from doppel.embed import Embedder  # heavy import, only when identifying

    idx = get_index()
    return Embedder(idx.model_id if idx else None, allow_fallback=False)


def terminals_df():
    return load_terminals()


META_COLS = ("part_no", "sap_no", "mpn", "maker", "local_or_imported", "description", "supplier", "type",
             "gender", "plating", "sealed", "wire_range")


def meta_for(tid: str) -> dict:
    df = terminals_df()
    out = {}
    if df is None:
        return out
    r = df[df.terminal_id == tid]
    keep = [c for c in META_COLS if c in df.columns]
    return {**out, **r[keep].iloc[0].to_dict()} if len(r) else out


def _jpeg(img: Image.Image, size: int = 360) -> bytes:
    img = img.copy()
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return buf.getvalue()


@lru_cache(maxsize=256)
def _thumb_bytes(tid: str, pass_: str) -> bytes | None:
    rect = config.RECTIFIED_DIR / tid / f"{tid}_{pass_}.jpg"
    if rect.exists():
        # The offline CLI already produced the approved crop.
        with Image.open(rect) as image:
            return _jpeg(image.convert("RGB"))
    return None


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    idx = get_index()
    return {"status": "ok", "index_loaded": idx is not None,
            "library_version": idx.library_version if idx else None,
            "mode": None if idx is None else "advisory",
            "terminals_in_index": 0 if idx is None else int(len(idx.terminals)),
            "terminal_list_loaded": terminals_df() is not None}


@app.get("/api/terminals")
def api_terminals():
    df = terminals_df()
    if df is None:
        return []
    cols = [c for c in ("terminal_id",) + META_COLS if c in df.columns]
    idx = get_index()
    return [{**row, **coverage(idx, row["terminal_id"])} for row in df[cols].to_dict("records")
            if row["terminal_id"] not in HOLDS and (idx is None or row["terminal_id"] in idx.terminals)]


@app.get("/api/thumb/{tid}/{pass_}")
def api_thumb(tid: str, pass_: str):
    if not re.fullmatch(r"T\d{2,4}", tid) or not re.fullmatch(r"P[1-5]", pass_):
        raise HTTPException(404, "not found")
    idx = get_index()
    if not idx or not any(p["photo_id"] == f"{tid}_{pass_}" for p in idx.photos):
        raise HTTPException(404, "No approved view")
    b = _thumb_bytes(tid, pass_)
    if b is None:
        raise HTTPException(404, "no photo for this view")
    return Response(b, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/mpn")
def api_mpn(request: Request, mpn: str, maker: str | None = None):
    df = terminals_df()
    if df is None:
        raise HTTPException(503, "Terminal list not loaded: put data/terminals.csv in place (scripts/import_terminals.py).")
    res = lookup(df, mpn, maker)
    idx = get_index()
    entry = LOG.append(request.state.identity["username"], {"type": "mpn_lookup", "query": mpn, "maker": maker,
                                     "result": res, "library_version": idx.library_version if idx else None})
    return {**res, "reference": entry["payload"]["reference"]}


class Identification(BaseModel):
    type: str
    enrolled_count: int
    decision: str
    calibrated: bool
    candidates: list[dict]
    input: str
    model_id: str
    variant: str
    library_version: int
    next_view: NextView | None
    reference: str
    markers: int
    crop: str


@app.post("/api/identify", response_model=Identification)
async def api_identify(request: Request, photo: UploadFile = File(...)):
    idx = get_index()
    if idx is None:
        raise HTTPException(503, "No library index yet. Run scripts/embed_photos.py then scripts/build_index.py.")
    raw = await photo.read()
    from doppel.capture import Retake, live_crop

    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except OSError as exc:
        raise HTTPException(422, "Unreadable photo: retake") from exc
    try:
        crop, markers = live_crop(np.array(img)[:, :, ::-1].copy())
    except Retake as exc:
        raise HTTPException(422, str(exc)) from exc
    img = Image.fromarray(crop[:, :, ::-1])
    crop_b64 = "data:image/jpeg;base64," + base64.b64encode(_jpeg(img, 480)).decode()
    vec = get_embedder().embed([img])[idx.variant]
    ranked = idx.search(vec, k=3)[0]["candidates"]
    candidates = [{"terminal_id": c["terminal_id"], "score": c["score"], **meta_for(c["terminal_id"])}
                  for c in ranked]
    # A8 separation policy is deferred. No view has been established as discriminative.
    payload = {"type": "identify", "enrolled_count": len(idx.terminals),
                "library_version": idx.library_version, "next_view": None,
               "decision": "advisory", "calibrated": False,
               "candidates": candidates, "input": "rectified crop", "model_id": idx.model_id,
               "variant": idx.variant}
    entry = LOG.append(request.state.identity["username"], payload)  # NFR-R3: logged before it is shown
    return {**payload, "reference": entry["payload"]["reference"], "markers": markers, "crop": crop_b64}


class Decision(BaseModel):
    check_reference: str
    action: str                  # confirm | reject | escalate | no_match
    terminal_id: str | None = None
    condition: str | None = None  # loose | crimped | in housing (FR-6.8, O-1)
    reason: str | None = None


@app.post("/api/decision")
def api_decision(request: Request, d: Decision):
    if d.action not in {"confirm", "reject", "escalate", "no_match"}:
        raise HTTPException(422, "unknown action")
    check = LOG.check(d.check_reference)
    if not check or check["type"] != "identify":
        raise HTTPException(422, "Unknown identification reference")
    if d.action == "confirm":
        if d.terminal_id not in {c["terminal_id"] for c in check["candidates"]}:
            raise HTTPException(422, "Choose a ranked candidate")
    elif d.terminal_id is not None:
        raise HTTPException(422, "Only confirmation selects a terminal")
    payload = {"type": "decision", "library_version": check["library_version"], **d.model_dump()}
    if d.action == "no_match":
        if "enrolled_count" not in check:
            raise HTTPException(422, "Repeat the check to obtain library coverage")
        payload["message"] = (
            f"Not found in Doppel's library ({check['enrolled_count']} of ~3,000 terminals enrolled). "
            "This is not a stock check: try MPN lookup or ask the warehouse before buying."
        )
    try:
        entry = LOG.append(request.state.identity["username"], payload)
    except AlreadyDecided as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"ok": True, "reference": entry["payload"]["reference"], "message": payload.get("message")}


class Correction(BaseModel):
    original_reference: str
    note: str


@app.post("/api/correction")
def api_correction(request: Request, c: Correction):
    original = LOG.check(c.original_reference)
    if not original or original.get("type") != "decision" or not c.note.strip():
        raise HTTPException(422, "Provide the original decision reference and a correction note")
    entry = LOG.append(request.state.identity["username"], {"type": "correction", **c.model_dump(),
                                     "check_reference": original["check_reference"],
                                     "library_version": original["library_version"]})
    return {"ok": True, "reference": entry["payload"]["reference"]}


@app.get("/api/log/verify")
def api_log_verify():
    ok, bad = LOG.verify()
    return {"ok": ok, "first_bad_entry": bad}


@app.get("/api/log/recent")
def recent_checks() -> list[dict]:
    """FR-9. Only the fields displayed in the five recent rows."""
    rows = []
    for timestamp, check, decision in LOG.checks()[:5]:
        sap = next((c.get("sap_no") for c in check.get("candidates", [])
                    if decision.get("action") == "confirm"
                    and c["terminal_id"] == decision.get("terminal_id")), None)
        rows.append({"reference": check["reference"], "time": timestamp,
                     "action": decision.get("action"), "sap_no": sap})
    return rows


@app.get("/api/log/check")
def open_check(reference: str) -> dict:
    """FR-6. Reopen an undecided identification without logging another search."""
    for _, check, decision in LOG.checks():
        if check["reference"] != reference:
            continue
        if decision:
            raise HTTPException(409, "This check already has a final outcome.")
        if "enrolled_count" not in check:
            raise HTTPException(409, "Repeat the check to obtain library coverage")
        if not check.get("candidates"):
            raise HTTPException(409, "No candidates available. Repeat the photo check.")
        fields = ("terminal_id", "sap_no", "part_no", "maker", "mpn", "gender",
                  "sealed", "plating", "local_or_imported")
        return {"reference": reference, "enrolled_count": check["enrolled_count"],
                "next_view": None, "candidates": [
                    {k: c[k] for k in fields if k in c} for c in check["candidates"]]}
    raise HTTPException(404, "Unknown identification reference")
