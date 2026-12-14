"""Embed every photo with frozen DINOv3 and save vectors (run on Colab GPU, or CPU for small sets).

Usage:
    python scripts/embed_photos.py                         # raw photos from data/photos
    python scripts/embed_photos.py --source rectified      # marker-corrected crops (recommended once they exist)
Output: results/emb_<model>_<source>.npz with ids, passes, paths, model_id and the 3 vector variants.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.data import list_photos  # noqa: E402
from doppel.embed import Embedder, save_embeddings  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["photos", "rectified"], default="photos")
    ap.add_argument("--model", default=config.MODEL_ID)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    root = config.PHOTOS_DIR if a.source == "photos" else config.RECTIFIED_DIR
    df = list_photos(root)
    if df.empty:
        sys.exit(f"No photos in {root}")
    emb = Embedder(a.model)
    E = emb.embed(df.path.tolist(), batch_size=a.batch)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / f"emb_{emb.model_id.split('/')[-1]}_{a.source}.npz"
    save_embeddings(out, df.terminal_id, df["pass"], df.path, E, emb.model_id)
    print(f"Saved {len(df)} x {E['concat'].shape[1]}-d (concat) to {out}  model={emb.model_id}")


if __name__ == "__main__":
    main()
