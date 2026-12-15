"""Sort raw iPhone photos into data/photos/<Txx>/<Txx>_<Pn>.jpg using the QR pass cards.

Shooting protocol: photograph the pass card (QR "DOPPEL|P1"), then every
terminal in CSV row order. A missing terminal gets the SKIP card photographed in its place.
"DOPPEL|END" (optional) closes a pass. Photos are processed in capture order (EXIF time, then name).

Usage:
    python scripts/organize_photos.py --raw data/raw --out data/photos            # dry run (default)
    python scripts/organize_photos.py --raw data/raw --out data/photos --apply    # copy files
Writes <out>/manifest.csv (source, target, sha256, pass, terminal_id) when --apply is given.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


def capture_key(p: Path):
    try:
        exif = Image.open(p).getexif()
        t = exif.get(36867) or exif.get(306) or ""  # DateTimeOriginal / DateTime
    except Exception:
        t = ""
    return (str(t), p.name)


def read_qr(p: Path) -> str | None:
    im = np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))[:, :, ::-1]
    h, w = im.shape[:2]
    s = 1600 / max(h, w)
    if s < 1:
        im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(im)
    return text if text and text.startswith(config.QR_PREFIX) else None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(raw: Path, terminal_ids: list[str]):
    files = sorted((p for p in raw.iterdir() if p.suffix.lower() in IMG_EXT), key=capture_key)
    out, warnings = [], []
    cur_pass, idx, counts = None, 0, {}
    for p in files:
        code = read_qr(p)
        if code:
            # Kit v2 cards carry extra fields ("DOPPEL|P1|T01-T100"); only field 1 is the pass.
            tag = code[len(config.QR_PREFIX):].upper().split("|")[0].strip()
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
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    try:
        tids = terminal_ids(a.n)
    except ValueError as exc:
        ap.error(str(exc))
    items, warnings = plan(a.raw, tids)
    for p, tid, ps in items:
        print(f"{p.name:>20} -> {tid}/{tid}_{ps}{p.suffix.lower()}")
    for w in warnings:
        print("WARNING:", w)
    print(f"{len(items)} photos planned, {len(warnings)} warnings. {'Applying.' if a.apply else 'Dry run: add --apply.'}")
    if not a.apply:
        return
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
