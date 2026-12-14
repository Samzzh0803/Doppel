"""Doppel web API + phone-friendly page (Phase 1).

Run:  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
      then open http://localhost:8000 (or http://<laptop-ip>:8000 from a phone on the same Wi-Fi)

Endpoints
  GET  /health                 status, whether index/model/terminal list are loaded
  GET  /api/terminals          terminal list (only fields the UI needs)
  GET  /api/mpn?mpn=&maker=    MPN lookup (FR-7.5/7.6), logged
  POST /api/identify           photo upload -> rectify (if markers) -> embed -> top-3, logged
  POST /api/decision           user confirms / picks / rejects / escalates (FR-6.8, FR-8), logged
  GET  /api/log/verify         hash-chain check (NFR-D3)
  GET  /api/thumb/{tid}/{pass} library photo of a terminal (tight crop of the rectified view), for the UI
Phase 1 shortcuts: no login yet (FR-1), JSONL log instead of PostgreSQL, numpy index.
"""
from __future__ import annotations

import base64
import io
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.data import load_terminals  # noqa: E402
from doppel.decision_log import DecisionLog  # noqa: E402
from doppel.index import LibraryIndex  # noqa: E402
from doppel.mpn import lookup  # noqa: E402

app = FastAPI(title="Doppel")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")
INDEX_PATH = config.MODELS_DIR / "index.npz"
LOG = DecisionLog(config.DATA_DIR / "decision_log.jsonl")


@lru_cache(maxsize=1)
def get_index() -> LibraryIndex | None:
    return LibraryIndex.load(INDEX_PATH) if INDEX_PATH.exists() else None


@lru_cache(maxsize=1)
def get_embedder():
    from doppel.embed import Embedder  # heavy import, only when identifying

    idx = get_index()
    return Embedder(idx.model_id if idx else None, allow_fallback=False)


def terminals_df():
    return load_terminals()


META_COLS = ("part_no", "sap_no", "mpn", "maker", "local_or_imported", "description", "supplier", "type",
             "gender", "plating", "sealed", "wire_range")


@lru_cache(maxsize=1)
def library_sizes() -> dict:
    """Median measured length/width per terminal over its library views (results/measurements.csv)."""
    p = config.RESULTS_DIR / "measurements.csv"
    if not p.exists():
        return {}
    import pandas as pd

    m = pd.read_csv(p)
    m = m[m.status == "ok"].groupby("terminal_id")[["length_mm", "width_mm"]].median().round(1)
    return m.to_dict("index")


def meta_for(tid: str) -> dict:
    df = terminals_df()
    out = {"size": library_sizes().get(tid)}
    if df is None:
        return out
    r = df[df.terminal_id == tid]
    keep = [c for c in META_COLS if c in df.columns]
    return {**out, **r[keep].iloc[0].to_dict()} if len(r) else out


def _tight_crop(bgr: np.ndarray, pad: int = 30) -> np.ndarray:
    import cv2

    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Background by large median filter (same idea as measure.measure): Otsu fails on shaded paper.
    bg = cv2.medianBlur(g, 151)
    diff = cv2.absdiff(bg, g)
    th = cv2.morphologyEx((diff > 25).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ys, xs = np.where(th > 0)
    if len(xs) < 50:
        return bgr
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, bgr.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, bgr.shape[1])
    return bgr[y0:y1, x0:x1]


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
        bgr = np.array(Image.open(rect).convert("RGB"))[:, :, ::-1]
        return _jpeg(Image.fromarray(_tight_crop(bgr)[:, :, ::-1].copy()))
    raw = config.PHOTOS_DIR / tid / f"{tid}_{pass_}.jpg"
    if raw.exists():
        return _jpeg(ImageOps.exif_transpose(Image.open(raw)).convert("RGB"))
    return None


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    idx = get_index()
    return {"status": "ok", "index_loaded": idx is not None,
            "mode": None if idx is None else ("calibrated" if idx.threshold is not None else "advisory"),
            "terminals_in_index": 0 if idx is None else int(len(idx.terminals)),
            "terminal_list_loaded": terminals_df() is not None}


@app.get("/api/terminals")
def api_terminals():
    df = terminals_df()
    if df is None:
        return []
    cols = [c for c in ("terminal_id",) + META_COLS if c in df.columns]
    sizes = library_sizes()
    return [{**r, "size": sizes.get(r["terminal_id"])} for r in df[cols].to_dict("records")]


@app.get("/api/thumb/{tid}/{pass_}")
def api_thumb(tid: str, pass_: str):
    if not re.fullmatch(r"T\d{2,4}", tid) or not re.fullmatch(r"P[1-5]", pass_):
        raise HTTPException(404, "not found")
    b = _thumb_bytes(tid, pass_)
    if b is None:
        raise HTTPException(404, "no photo for this view")
    return Response(b, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/mpn")
def api_mpn(mpn: str, maker: str | None = None):
    df = terminals_df()
    if df is None:
        raise HTTPException(503, "Terminal list not loaded: put data/terminals.csv in place (scripts/import_terminals.py).")
    res = lookup(df, mpn, maker)
    entry = LOG.append("anonymous", {"type": "mpn_lookup", "query": mpn, "maker": maker, "result": res["kind"]})
    return {**res, "reference": entry["payload"]["reference"]}


@app.post("/api/identify")
async def api_identify(photo: UploadFile = File(...)):
    idx = get_index()
    if idx is None:
        raise HTTPException(503, "No library index yet. Run scripts/embed_photos.py then scripts/build_index.py.")
    raw = await photo.read()
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    size, used, markers, crop_b64 = None, "raw photo (no markers found)", 0, None
    try:
        from doppel.measure import crop_part, measure, rectify

        bgr = np.array(img)[:, :, ::-1].copy()
        rect = rectify(bgr)
        if rect is not None:
            m = measure(rect)
            if m:
                size = {"length_mm": m.length_mm, "width_mm": m.width_mm, "note": m.note}
            img = Image.fromarray(crop_part(rect)[:, :, ::-1])
            markers = len(rect.markers_found)
            used = f"rectified crop ({markers} markers)"
            crop_b64 = "data:image/jpeg;base64," + base64.b64encode(_jpeg(img, 480)).decode()
    except Exception as e:  # measurement must never block identification
        used = f"raw photo (rectify failed: {e})"
    vec = get_embedder().embed([img])[idx.variant]
    r = idx.search(vec)[0]
    r["candidates"] = [{**c, **meta_for(c["terminal_id"])} for c in r["candidates"] if c["confidence"] >= 0.05]
    payload = {"type": "identify", "decision": r["decision"], "calibrated": r["calibrated"],
               "candidates": r["candidates"], "size": size, "input": used, "model_id": idx.model_id,
               "variant": idx.variant, "threshold": idx.threshold, "temperature": idx.temperature}
    entry = LOG.append("anonymous", payload)  # NFR-R3: logged before it is shown
    return {**payload, "reference": entry["payload"]["reference"], "markers": markers, "crop": crop_b64}


class Decision(BaseModel):
    check_reference: str
    action: str                  # accept | pick | reject | escalate | not_in_stock
    terminal_id: str | None = None
    condition: str | None = None  # loose | crimped | in housing (FR-6.8, O-1)
    reason: str | None = None


@app.post("/api/decision")
def api_decision(d: Decision):
    if d.action not in {"accept", "pick", "reject", "escalate", "not_in_stock"}:
        raise HTTPException(422, "unknown action")
    entry = LOG.append("anonymous", {"type": "decision", **d.model_dump()})
    return {"ok": True, "reference": entry["payload"]["reference"]}


@app.get("/api/log/verify")
def api_log_verify():
    ok, bad = LOG.verify()
    return {"ok": ok, "first_bad_entry": bad}
