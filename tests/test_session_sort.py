from pathlib import Path

import cv2
import pytest
from PIL import Image

from doppel.session_sort import session_plan
from scripts import organize_photos as sorter


def shoot():
    tags = ["SETUP", "P1", None, None, "P2", None, None, "P3", None,
            "SKIP", None, None, "P4", "END"] + [None] * 6
    return [(Path(f"frame_{i}.jpg"), tag) for i, tag in enumerate(tags)]


def test_late_card_and_audit():
    result = session_plan(shoot(), ["T01", "T02"], {})
    assert [(p.stem, tid, ps) for p, tid, ps in result.photos[-3:]] == [
        ("frame_8", "T01", "P3"), ("frame_10", "T01", "P4"), ("frame_11", "T02", "P4")]
    assert [p.name for _, p in result.supporting[1:]] == [
        f"parking_sheet_{i}.jpg" for i in range(1, 6)] + ["parking_sheets_all.jpg"]


def test_reject_bad_boundary():
    frames = shoot()
    del frames[10]
    with pytest.raises(ValueError, match="boundary"):
        session_plan(frames, ["T01", "T02"], {})


def test_short_pass_requires_review_and_preserves_holds():
    frames = shoot()
    ids = ["T01", "T02"]
    review = {p.name: {} for p, _ in frames}
    for p, tid, ps in session_plan(frames, ids, {}).photos:
        review[p.name] = {"pass": ps, "slot": tid, "status": "active"}
    review["frame_10.jpg"]["status"] = "hold"
    del frames[2], review["frame_2.jpg"]
    with pytest.raises(ValueError, match="gap"):
        session_plan(frames, ids, {})
    result = session_plan(frames, ids, review)
    assert result.photos[0][1:] == ("T02", "P1")
    assert all(p.name != "frame_10.jpg" for p, _, _ in result.photos)


def test_subseconds_break_filename_order(tmp_path):
    for name, fraction in [("a.jpg", "1"), ("b.jpg", "09")]:
        exif = Image.Exif()
        exif[34665] = {36867: "2026:01:01 12:00:00", 37521: fraction}
        Image.new("RGB", (8, 8)).save(tmp_path / name, exif=exif)
    assert sorted(tmp_path.iterdir(), key=sorter.capture_key)[0].name == "b.jpg"


@pytest.mark.parametrize("retry", [True, False])
def test_qr_exception_logs_and_continues(tmp_path, monkeypatch, caplog, retry):
    path = tmp_path / "synthetic.jpg"
    Image.new("RGB", (80, 80)).save(path)

    class Decoder:
        sizes = []

        def detectAndDecode(self, frame):
            self.sizes.append(frame.shape[0])
            if not retry or len(self.sizes) == 1:
                raise cv2.error("mock convex hull")
            return "DOPPEL|END", None, None

    monkeypatch.setattr(cv2, "QRCodeDetector", Decoder)
    assert sorter.read_qr(path) == ("DOPPEL|END" if retry else None)
    assert Decoder.sizes == [80, 60]
    assert path.name in caplog.text
