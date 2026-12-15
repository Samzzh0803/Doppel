import hashlib

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from doppel import config
from doppel.capture_audit import audit, native_scale


def test_scale_preserves_native_spacing_under_rotation():
    ppm = 4
    side = int(config.MAT_MM * ppm)
    mat = np.full((side, side), 255, np.uint8)
    markers = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
    width = int(config.MARKER_MM * ppm)
    for i, (x, y) in config.MARKER_TL_MM.items():
        x, y = int(x * ppm), int(y * ppm)
        mat[y:y + width, x:x + width] = cv2.aruco.generateImageMarker(markers, i, width)
    count, scale = native_scale(np.rot90(mat))
    assert count == 4 and scale == pytest.approx(ppm, abs=0.01)


def test_held_frame_included_missing_scale_flagged_and_hash_checked(tmp_path):
    frame = tmp_path / "blank.jpg"
    Image.new("RGB", (160, 160)).save(frame)
    digest = hashlib.sha256(frame.read_bytes()).hexdigest()
    mapping = tmp_path / "mapping.csv"
    pd.DataFrame([["", "", "", "", ""], [frame.name, "P4", "T01", "hold", digest]],
                 columns=["source", "pass", "slot", "status", "sha256"]).to_csv(mapping, index=False)
    data = audit(tmp_path, mapping)
    assert len(data) == 1 and data.iloc[0].scale_outlier and data.iloc[0].markers == 0
    assert pd.isna(data.iloc[0].zoom)
    Image.new("RGB", (64, 64)).save(frame)
    with pytest.raises(ValueError, match="hash"):
        audit(tmp_path, mapping)
