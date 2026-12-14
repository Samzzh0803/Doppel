"""Synthetic marker mat with a 20 x 5 mm dark bar: rectify + measure must recover it."""
import cv2
import numpy as np
from doppel import config
from doppel.measure import measure, rectify

def make_mat(ppm=8, drop=None):
    size = int(config.MAT_MM * ppm)
    img = np.full((size, size, 3), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
    m = int(config.MARKER_MM * ppm)
    for i, (x, y) in config.MARKER_TL_MM.items():
        if i == drop:
            continue
        img[int(y*ppm):int(y*ppm)+m, int(x*ppm):int(x*ppm)+m] = cv2.cvtColor(cv2.aruco.generateImageMarker(d, i, m), cv2.COLOR_GRAY2BGR)
    x0, y0 = int(60 * ppm), int(70 * ppm)
    cv2.rectangle(img, (x0, y0), (x0 + 20 * ppm - 1, y0 + 5 * ppm - 1), (40, 40, 40), -1)
    big = np.full((size + 200, size + 200, 3), 255, np.uint8); big[100:-100, 100:-100] = img
    H = np.float32([[1, 0.05, 0], [0.03, 1, 0], [1e-5, 2e-5, 1]])  # mild perspective
    return cv2.warpPerspective(big, H, (big.shape[1] + 100, big.shape[0] + 100), borderValue=(255, 255, 255))

def test_rectify_and_measure():
    r = rectify(make_mat())
    assert r is not None and r.markers_found == [0, 1, 2, 3] and r.reproj_err_mm < 0.3
    m = measure(r)
    assert abs(m.length_mm - 20) < 0.6 and abs(m.width_mm - 5) < 0.6

def test_three_markers_enough():
    assert rectify(make_mat(drop=2)) is not None
