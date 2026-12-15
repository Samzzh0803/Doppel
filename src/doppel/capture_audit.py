"""Read-only native capture audit for A1/A2. Never constructs crops or embeddings."""

from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from . import config
from .measure import _detector


def native_scale(gray: np.ndarray) -> tuple[int, float]:
    """Median pixels/mm between known marker centres in the original image."""
    pad = max(gray.shape) // 40
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    corners, ids, _ = _detector().detectMarkers(padded)
    if ids is None:
        return 0, float("nan")
    centers = {int(i): c.reshape(4, 2).mean(axis=0) for i, c in zip(ids.ravel(), corners)
               if int(i) in config.MARKER_TL_MM}
    scales = []
    for i, j in combinations(centers, 2):
        mm = np.linalg.norm(np.subtract(config.MARKER_TL_MM[i], config.MARKER_TL_MM[j]))
        scales.append(np.linalg.norm(centers[i] - centers[j]) / mm)
    return len(centers), float(np.median(scales)) if scales else float("nan")


def capture_row(path: Path, expected_hash: str) -> dict:
    """Verify source integrity and read EXIF before applying display orientation."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Source hash changed for {path.name}")
    with Image.open(path) as image:
        exif = image.getexif().get_ifd(34665)
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        count, scale = native_scale(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        return {
            "lens": exif.get(42036, ""), "width": image.width, "height": image.height,
            "markers": count, "px_per_mm": scale,
            **{key: float(exif[tag]) if tag in exif else None for key, tag in
               (("focal_mm", 37386), ("equiv_mm", 41989), ("zoom", 41988))},
        }


def audit(raw: Path, mapping: Path) -> pd.DataFrame:
    """Include held terminal frames. Flag missing scales and within-pass IQR outliers."""
    rows = []
    for row in pd.read_csv(mapping, dtype=str, keep_default_na=False).to_dict("records"):
        if not row["pass"]:
            continue
        name = row["source"]
        if not name or Path(name).name != name:
            raise ValueError("Expected a source filename")
        rows.append(dict(source=name, slot=row["slot"], session_pass=row["pass"],
                         status=row["status"], **capture_row(raw / name, row["sha256"])))
    if not rows:
        raise ValueError("No terminal captures in mapping")
    frame = pd.DataFrame(rows)
    groups = frame.groupby("session_pass").px_per_mm
    q1, q3 = (groups.transform("quantile", q) for q in (0.25, 0.75))
    fence = 1.5 * (q3 - q1)
    frame["scale_outlier"] = ~frame.px_per_mm.between(q1 - fence, q3 + fence)
    return frame
