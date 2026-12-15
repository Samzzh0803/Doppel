"""Marker-mat rectification and size measurement (SRS FR-4; SDS A2, A3 — Phase 1 version).

What this does now:  ArUco detect -> homography (>= 3 markers) -> top-down image at RECTIFY_PX_PER_MM
-> threshold the white work area -> largest blob's min-area rectangle -> length/width in mm.
What it does NOT do yet (SDS A2/A3 full): lens undistortion with per-phone intrinsics, tilt check
from solvePnP, height correction, GrabCut edges, tab width, uncertainty propagation.
Known: measured size includes the carrier strip if still attached; source photos ~8 px/mm.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config


@dataclass
class Rectified:
    image: np.ndarray            # BGR, (MAT_MM*ppm)^2
    markers_found: list[int]
    reproj_err_mm: float
    px_per_mm: int


@dataclass
class Measurement:
    length_mm: float
    width_mm: float
    angle_deg: float
    area_mm2: float
    note: str = "bounding box of largest blob; includes carrier strip if attached; no height correction"


def _detector():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
    return cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())


def marker_dst_mm(marker_id: int) -> np.ndarray:
    x, y = config.MARKER_TL_MM[marker_id]
    m = config.MARKER_MM
    return np.float32([[x, y], [x + m, y], [x + m, y + m], [x, y + m]])


def rectify(bgr: np.ndarray, ppm: int = config.RECTIFY_PX_PER_MM, min_markers: int = 3) -> Rectified | None:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # White padding: ArUco needs a light border around each marker, so a marker touching the photo
    # edge is missed without it (4 of the first 82 real photos). Corners are shifted back after.
    pad = max(gray.shape) // 40
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    corners, ids, _ = _detector().detectMarkers(padded)
    if ids is None:
        return None
    src, dst, found = [], [], []
    for c, i in zip(corners, ids.ravel()):
        if int(i) in config.MARKER_TL_MM:
            src.append(c[0] - pad)
            dst.append(marker_dst_mm(int(i)))
            found.append(int(i))
    if len(found) < min_markers:
        return None
    src, dst = np.concatenate(src).astype(np.float32), np.concatenate(dst) * ppm
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    size = int(config.MAT_MM * ppm)
    warped = cv2.warpPerspective(bgr, H, (size, size), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    err = np.linalg.norm(cv2.perspectiveTransform(src[None], H)[0] - dst, axis=1).mean() / ppm
    return Rectified(warped, sorted(found), float(err), ppm)


def work_area(rect: Rectified) -> np.ndarray:
    a, b = (int(v * rect.px_per_mm) for v in config.WORK_AREA_MM)
    return rect.image[a:b, a:b]


def measure(rect: Rectified, min_area_px: int = 400) -> Measurement | None:
    inner = work_area(rect)
    g8 = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    # Background = large median filter: removes the part instead of smearing it (a Gaussian blur
    # here created a halo that inflated sizes by several mm; fixed 2 Dec 2026, see tests/test_measure.py).
    k = min(int(15 * rect.px_per_mm) | 1, 255)
    bg = cv2.medianBlur(g8, k).astype(np.float32)
    g = g8.astype(np.float32)
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    mask = ((np.abs(g - bg) > 25) | (hsv[:, :, 1] > 60)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    keep = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_area_px]
    if not keep:
        return None
    k = max(keep, key=lambda i: st[i, cv2.CC_STAT_AREA])
    pts = np.column_stack(np.where(lab == k))[:, ::-1].astype(np.float32)
    (_, _), (w, h), ang = cv2.minAreaRect(pts)
    ppm = rect.px_per_mm
    L, W = max(w, h) / ppm, min(w, h) / ppm
    return Measurement(round(L, 2), round(W, 2), float(ang), round(st[k, cv2.CC_STAT_AREA] / ppm**2, 2))


def part_mask(rect: Rectified) -> np.ndarray:
    """Find the dominant component against local mat shading (A3).

    Filter before restricting to the work area so a part at the field edge
    does not become a replicated background pixel. Keep thin carrier strips.
    """
    ppm = rect.px_per_mm
    gray = cv2.cvtColor(rect.image, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(gray, min(15 * ppm | 1, 255))
    a, b = (int(v * ppm) for v in config.WORK_AREA_MM)
    delta = cv2.absdiff(gray, bg)[a:b, a:b]
    mask = (delta > 25).astype(np.uint8)
    mask = cv2.medianBlur(mask, 3)  # discard isolated pixels before bridging small gaps
    gap = max(3, int(1.3 * ppm) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return np.zeros_like(mask)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < ppm ** 2:
        return np.zeros_like(mask)
    return (labels == k).astype(np.uint8)


def crop_part(rect: Rectified, pad_mm: float = 3.0, *, min_span_mm: float = 0) -> np.ndarray:
    """Return the padded part crop for A4. Reject empty fields before embedding."""
    inner = work_area(rect)
    x, y, w, h = cv2.boundingRect(part_mask(rect))
    if not w or not h or max(w, h) < min_span_mm * rect.px_per_mm:
        raise ValueError("No foreground component in the work area")
    pad = max(0, round(pad_mm * rect.px_per_mm))
    return inner[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
