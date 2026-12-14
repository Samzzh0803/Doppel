"""Sanity-check the sorted photo folder before running anything. Run this first.

Prints: photos per pass, terminals missing a pass, files with bad names, duplicates by SHA-256,
and whether a real test (query) set exists yet.
Usage: python scripts/check_dataset.py [--photos data/photos]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.data import list_photos, load_terminals  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=Path, default=config.PHOTOS_DIR)
    a = ap.parse_args()
    df = list_photos(a.photos)
    if df.empty:
        print("No photos found. Expected data/photos/T01/T01_P1.jpg ...")
        return 1
    meta = load_terminals()
    expected = meta.terminal_id.tolist() if meta is not None else sorted(df.terminal_id.unique())
    for p in sorted(df["pass"].unique()):
        have = set(df[df["pass"] == p].terminal_id)
        missing = [t for t in expected if t not in have]
        print(f"{p}: {len(have)} terminals" + (f"; missing {missing}" if missing else ""))
    hashes = df.path.map(lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
    dup = df[hashes.duplicated(keep=False)]
    if len(dup):
        print("WARNING: identical files:\n", dup.path.tolist())
    nq = (df.role == "query").sum()
    if nq == 0:
        print("\nNO TEST SET YET: only library passes exist. Any accuracy number now is provisional "
              "(see run_eval.py --provisional). Shoot P3/P4 next.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
