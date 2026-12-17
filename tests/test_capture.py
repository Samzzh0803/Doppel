"""Synthetic capture failures must stop before retrieval (C5/A1)."""

import cv2
import numpy as np
import pytest

from doppel import capture, measure
from tests.test_measure import make_mat


@pytest.mark.parametrize("tone", [(55, 72, 99), (152, 181, 224), (75, 79, 78)])
def test_hand_obscuring_terminal(tone):
    # Palm and fingers on a mat with visible markers. Includes a neutral glove.
    mat = make_mat()
    cv2.ellipse(mat, (710, 750), (190, 160), 0, 0, 360, tone, -1)
    for x in range(590, 860, 65):
        cv2.line(mat, (x, 700), (x, 430), tone, 54)
    with pytest.raises(capture.Retake) as err:
        capture.live_crop(mat)
    assert str(err.value) == capture.BLOCKED


def test_blurry_terminal_with_sharp_mat(monkeypatch):
    rect = measure.rectify(make_mat())
    area = measure.work_area(rect)
    area[:] = cv2.GaussianBlur(area, (51, 51), 8)
    monkeypatch.setattr(measure, "rectify", lambda _: rect)
    with pytest.raises(capture.Retake, match="blurry"):
        capture.live_crop(rect.image)


def test_qr_card():
    qr = cv2.QRCodeEncoder_create().encode("DOPPEL|SETUP")
    field = np.full((500, 500, 3), 255, np.uint8)
    field[100:400, 100:400] = cv2.resize(qr, (300, 300), interpolation=cv2.INTER_NEAREST)[:, :, None]
    with pytest.raises(capture.Retake, match="QR card"):
        capture.check_field(field)


@pytest.mark.parametrize("level,reason", [(10, "too dark"), (250, "washed out"), (120, "blurry")])
def test_no_usable_detail(level, reason):
    with pytest.raises(capture.Retake, match=reason):
        capture.live_crop(np.full((600, 600, 3), level, np.uint8))


def test_no_markers():
    photo = np.full((600, 600, 3), 200, np.uint8)
    cv2.circle(photo, (300, 300), 200, (70, 80, 100), -1)
    with pytest.raises(capture.Retake, match="markers"):
        capture.live_crop(photo)


def test_valid_crop_unchanged_even_if_qr_decoder_fails(monkeypatch):
    class FailedDecoder:
        def detectAndDecode(self, _):
            raise cv2.error("unreadable pattern")

    monkeypatch.setattr(cv2, "QRCodeDetector", FailedDecoder)
    mat = make_mat(drop=2)
    crop, markers = capture.live_crop(mat)
    assert markers == 3
    np.testing.assert_array_equal(crop, measure.crop_part(measure.rectify(mat)))
