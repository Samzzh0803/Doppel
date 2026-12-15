"""Plan QR sorting in EXIF timestamp, subsecond and filename order (FR-3.3).

Usage: python scripts/organize_photos.py --session2 [--mapping data/session2_mapping.csv] [--apply]
The default is a dry run. Session 2 handles the late P4 card, setup and audit
siblings of --out. A reviewed source CSV is required for a short P1 pass.
Ordinary shoots use python scripts/organize_photos.py --raw data/raw [--apply].
Originals are copied unchanged. The photo manifest records source, target, SHA-256, pass and ID.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.data import IMG_EXT, load_terminals  # noqa: E402

from doppel.session_sort import SessionPlan, session_plan  # noqa: E402

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


def capture_key(p: Path) -> tuple[str, str, str]:
    try:
        with Image.open(p) as photo:
            root = photo.getexif()
            exif = root.get_ifd(34665)
            stamp = exif.get(36867) or root.get(36867) or root.get(306, "")
            fraction = str(exif.get(37521) or root.get(37521) or "").strip()
            # Fractional seconds are decimal digits. 09 precedes 1, and 10 equals 1.
            return str(stamp), fraction.rstrip("0") if fraction.isdigit() else "", p.name
    except (OSError, ValueError, TypeError):
        logging.warning("%s has unreadable EXIF", p.name)
        return "", "", p.name


def read_qr(p: Path) -> str | None:
    with Image.open(p) as photo:
        im = np.array(ImageOps.exif_transpose(photo).convert("RGB"))[:, :, ::-1]
    h, w = im.shape[:2]
    scale = min(1.0, 1600 / max(h, w))
    for factor in (scale, scale * 0.75):
        try:
            frame = cv2.resize(im, (max(1, int(w * factor)), max(1, int(h * factor))),
                               interpolation=cv2.INTER_AREA)
            text, _, _ = cv2.QRCodeDetector().detectAndDecode(frame)
            return text if text and text.startswith(config.QR_PREFIX) else None
        except cv2.error as exc:
            logging.warning("QR decode failed for %s at scale %.3f (%s)", p.name, factor, exc)
    return None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(raw: Path) -> list[tuple[Path, str | None]]:
    files = sorted((p for p in raw.iterdir() if p.suffix.lower() in IMG_EXT), key=capture_key)
    frames = []
    for p in files:
        code = read_qr(p)
        tag = code[len(config.QR_PREFIX):].upper().split("|")[0].strip() if code else None
        frames.append((p, tag))
    return frames


def reviewed_plan(raw: Path, ids: list[str], mapping: Path | None = None) -> SessionPlan:
    frames = scan(raw)
    review = {}
    if mapping:
        with mapping.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["source"] in review:
                    raise ValueError("Duplicate source in reviewed mapping")
                review[row["source"]] = row
        if not review or any(sha256(p) != review.get(p.name, {}).get("sha256") for p, _ in frames):
            raise ValueError("Reviewed source hashes do not match this export")
    return session_plan(frames, ids, review)


def plan(raw: Path, terminal_ids: list[str]):
    frames = scan(raw)
    if any(tag == "P4" and i + 1 < len(frames) and frames[i + 1][1] == "END"
           for i, (_, tag) in enumerate(frames)):
        raise ValueError("Late P4 card detected. Use --session2 with the reviewed mapping.")
    out, warnings = [], []
    cur_pass, idx, counts = None, 0, {}
    for p, tag in frames:
        if tag:
            if tag.startswith("P"):
                if cur_pass and counts.get(cur_pass, 0) != len(terminal_ids):
                    warnings.append(f"{cur_pass}: {counts.get(cur_pass, 0)} positions, expected {len(terminal_ids)}")
                cur_pass, idx = tag, 0
                counts.setdefault(cur_pass, 0)
            elif tag == "SKIP" and cur_pass:
                idx += 1
                counts[cur_pass] += 1
            elif tag == "END" and cur_pass:
                if counts[cur_pass] != len(terminal_ids):
                    warnings.append(f"{cur_pass}: {counts[cur_pass]} positions, expected {len(terminal_ids)}")
                cur_pass = None
            continue  # SETUP and unknown cards are ignored
        if cur_pass is None:
            warnings.append(f"{p.name}: photo outside any pass (no pass card before it) - ignored")
            continue
        if idx >= len(terminal_ids):
            warnings.append(f"{p.name}: more photos than terminals in {cur_pass} - ignored")
            continue
        tid = terminal_ids[idx]
        out.append((p, tid, cur_pass))
        idx += 1
        counts[cur_pass] += 1
    if cur_pass and counts.get(cur_pass, 0) != len(terminal_ids):
        warnings.append(f"{cur_pass}: {counts[cur_pass]} positions, expected {len(terminal_ids)} (no END card)")
    return out, warnings


def terminal_ids(n: int | None = None) -> list[str]:
    """Use the actual sheet order. Only generate synthetic IDs without a sheet."""
    meta = load_terminals()
    if meta is None:
        if n is None or n <= 0:
            raise ValueError("Import terminals.csv or supply a positive --n")
        return [f"T{i:02d}" for i in range(1, n + 1)]
    if "terminal_id" not in meta or meta.empty:
        raise ValueError("Expected terminal_id rows in terminals.csv")
    ids = meta.terminal_id.tolist()
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"T[0-9]{2,4}", t) for t in ids):
        raise ValueError("Expected unique coded terminal IDs in terminals.csv")
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=config.RAW_DIR)
    ap.add_argument("--out", type=Path, default=config.PHOTOS_DIR)
    ap.add_argument("--n", type=int, default=None, help="number of terminals if no terminals.csv")
    ap.add_argument("--session2", action="store_true", help="P4 card follows the random throws")
    ap.add_argument("--mapping", type=Path, help="Reviewed session 2 CSV with source hashes and holds")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    try:
        tids = terminal_ids(a.n)
        if a.session2:
            default = a.raw.parent / "session2_mapping.csv"
            result = reviewed_plan(a.raw, tids, a.mapping or (default if default.exists() else None))
        elif a.mapping:
            ap.error("--mapping requires --session2")
        else:
            result = SessionPlan()
            result.photos, result.warnings = plan(a.raw, tids)
    except ValueError as exc:
        ap.error(str(exc))
    items, warnings = result.photos, result.warnings
    for src, rel in result.supporting:
        print(f"{src.name:>20} -> {rel}")
    for p, tid, ps in items:
        print(f"{p.name:>20} -> {tid}/{tid}_{ps}{p.suffix.lower()}")
    for w in warnings:
        print("WARNING:", w)
    print(f"{len(items)} photos planned, {len(warnings)} warnings. {'Applying.' if a.apply else 'Dry run: add --apply.'}")
    if not a.apply:
        return
    for src, rel in result.supporting:
        dst = a.out.parent / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        else:
            print("WARNING: exists, not overwritten:", dst)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "manifest.csv", "a", newline="") as f:
        w = csv.writer(f)
        for p, tid, ps in items:
            dst = a.out / tid / f"{tid}_{ps}{p.suffix.lower()}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                print("WARNING: exists, not overwritten:", dst)
                continue
            shutil.copy2(p, dst)
            w.writerow([p.name, str(dst.relative_to(a.out)), sha256(dst), ps, tid])


if __name__ == "__main__":
    main()
