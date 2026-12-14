"""Build the library index the app searches (library passes only; test passes never enter it).

Usage: python scripts/build_index.py results/emb_<...>.npz [--variant concat] [--out models/index.npz]
       [--temperature T] [--threshold S]
Without --threshold the app runs in ADVISORY mode (ranked candidates, never "Match"), as the SDS
requires until enough calibration checks exist (SDS A7, O-14).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.embed import load_embeddings  # noqa: E402
from doppel.index import LibraryIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("--variant", default=config.DEFAULT_VARIANT, choices=config.EMBED_VARIANTS)
    ap.add_argument("--out", type=Path, default=config.MODELS_DIR / "index.npz")
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args()
    z = load_embeddings(a.npz)
    lib = np.isin(z["passes"], config.LIBRARY_PASSES)
    idx = LibraryIndex(z[a.variant][lib], z["ids"][lib], a.variant, str(z["model_id"]), a.temperature, a.threshold)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    idx.save(a.out)
    print(f"Index: {lib.sum()} views, {len(idx.terminals)} terminals, variant={a.variant}, "
          f"mode={'calibrated' if a.threshold is not None else 'ADVISORY'} -> {a.out}")


if __name__ == "__main__":
    main()
