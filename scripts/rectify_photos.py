"""Rectify every sorted photo with the marker mat, crop the part, and measure it.

Outputs:
  data/rectified/<Txx>/<Txx>_<Pn>.jpg   tight crop of the part at 10 px/mm (use for embedding)
  results/measurements.csv              markers found, reprojection error, length/width (mm)
Usage: python scripts/rectify_photos.py [--photos data/photos] [--out data/rectified]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.data import list_photos  # noqa: E402
from doppel.measure import crop_part, measure, rectify  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=Path, default=config.PHOTOS_DIR)
    ap.add_argument("--out", type=Path, default=config.RECTIFIED_DIR)
    a = ap.parse_args()
    df = list_photos(a.photos)
    rows = []
    for r in df.itertuples():
        bgr = np.array(ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"))[:, :, ::-1].copy()
        rect = rectify(bgr)
        row = {"terminal_id": r.terminal_id, "pass": r._3, "source": Path(r.path).name}
        if rect is None:
            rows.append({**row, "status": "rejected: fewer than 3 markers found"})
            continue
        m = measure(rect)
        try:
            crop = crop_part(rect)
        except ValueError as exc:
            rows.append({**row, "status": f"rejected: {exc}"})
            continue
        dst = a.out / r.terminal_id / (Path(r.path).stem + ".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({**row, "status": "ok", "markers": ",".join(map(str, rect.markers_found)),
                     "reproj_err_mm": round(rect.reproj_err_mm, 3),
                     "length_mm": m.length_mm if m else None, "width_mm": m.width_mm if m else None})
    out = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.RESULTS_DIR / "measurements.csv", index=False)
    print(out.status.value_counts().to_string())
    print("Sizes include the carrier strip where attached; ~17.4 px/mm source -> not 0.1 mm accurate.")


if __name__ == "__main__":
    main()
