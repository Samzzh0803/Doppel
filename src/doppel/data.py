"""Find photos on disk and label them (terminal id, pass, role).

Expected layout (produced by scripts/organize_photos.py):
    data/photos/T01/T01_P1.jpg
    data/photos/T01/T01_P2.jpg
    ...
File name = <terminal_id>_<pass>[_<n>].<ext>. Role comes from the pass (see config).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from . import config

IMG_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
NAME_RE = re.compile(r"^(?P<tid>T\d{2,4})_(?P<pass>P\d+)(?:_(?P<n>\d+))?$", re.IGNORECASE)


def parse_name(path: Path) -> dict | None:
    m = NAME_RE.match(path.stem)
    if not m:
        return None
    return {"terminal_id": m["tid"].upper(), "pass": m["pass"].upper()}


def role_of(pass_id: str) -> str:
    if pass_id in config.LIBRARY_PASSES:
        return "gallery"
    if pass_id in config.QUERY_PASSES:
        return "query"
    return "unknown"


def list_photos(photos_dir: Path | str | None = None, verbose: bool = True) -> pd.DataFrame:
    """DataFrame with columns: path, terminal_id, pass, role. Skips files it can't parse (and says so)."""
    root = Path(photos_dir or config.PHOTOS_DIR)
    rows, skipped = [], []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        info = parse_name(p)
        if info is None:
            skipped.append(p.name)
            continue
        rows.append({"path": str(p), **info, "role": role_of(info["pass"])})
    df = pd.DataFrame(rows, columns=["path", "terminal_id", "pass", "role"])
    if verbose:
        print(f"{len(df)} photos, {df.terminal_id.nunique()} terminals in {root}")
        if len(df):
            print(df.groupby(["pass"]).size().to_string())
        if skipped:
            print(f"WARNING: skipped {len(skipped)} files with unexpected names, e.g. {skipped[:3]}")
    return df


def load_terminals(csv_path: Path | str | None = None) -> pd.DataFrame | None:
    """Thal metadata. Strips whitespace incl. non-breaking spaces (Thal's sheet has trailing \\xa0)."""
    p = Path(csv_path or config.TERMINALS_CSV)
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype=str).fillna("")
    for c in df.columns:
        df[c] = df[c].str.replace("\xa0", " ", regex=False).str.strip()
    return df
