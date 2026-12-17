"""C5/A1 live capture checks for the session-2 mat. No change to offline evaluation."""

import cv2
import numpy as np

from . import measure

BLUR = "Photo is blurry. Hold the phone steady, tap the terminal to focus and retake."
BLOCKED = "No terminal detected. Remove hands and other objects, then retake with one terminal."
CARD = "QR card detected. Replace the card with one terminal and retake."
EMPTY = "No part found on the mat: retake"
MARKERS = "No terminal detected. Place one terminal on the mat and retake with all four markers visible."


class Retake(ValueError):
    """A capture that should never reach retrieval."""


def sharp_edges(gray: np.ndarray) -> bool:
    """Require a short stretch of clear edges, independent of blank paper area."""
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.7)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    return np.count_nonzero(cv2.magnitude(dx, dy) > 150) >= 60


def check_field(field: np.ndarray) -> None:
    """Sample at 5 px/mm. A broad solid obstruction or extensive clutter hides the mat."""
    small = cv2.resize(field, (500, 500), interpolation=cv2.INTER_AREA)
    # Metal features can resemble finder patterns. Require a decoded symbol.
    try:
        decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(small)
    except (cv2.error, UnicodeDecodeError):
        decoded = ""
    if decoded:
        raise Retake(CARD)
    background = np.percentile(small[::5, ::5], 85, axis=(0, 1))
    foreground = np.max(np.abs(small.astype(np.float32) - background), axis=2) > 45
    solid = cv2.medianBlur(foreground.astype(np.uint8), 7)
    # Demo limits: 18% of the field or a solid region over 22 mm across.
    if solid.mean() > 0.18 or cv2.distanceTransform(solid, cv2.DIST_L2, 5).max() > 55:
        raise Retake(BLOCKED)


def live_crop(bgr: np.ndarray) -> tuple[np.ndarray, int]:
    """Return the unchanged retrieval crop and marker count or an actionable retake."""
    rect = measure.rectify(bgr)
    if rect is None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if gray.max() < 65:
            raise Retake("Photo is too dark. Add light and retake with the mat visible.")
        if gray.min() > 235:
            raise Retake("Photo is washed out. Reduce glare and retake with the mat visible.")
        if not sharp_edges(gray):
            raise Retake(BLUR)
        raise Retake(MARKERS)
    field = measure.work_area(rect)
    check_field(field)
    try:
        crop = measure.crop_part(rect, min_span_mm=6)
    except ValueError as exc:
        raise Retake(EMPTY) from exc
    if not sharp_edges(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)):
        raise Retake(BLUR)
    return crop, len(rect.markers_found)
