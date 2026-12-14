"""QR-card sorting on a simulated shoot: pass card, 3 terminals, one SKIP."""
import cv2
import numpy as np
from scripts.organize_photos import plan

def qr_img(text):
    enc = cv2.QRCodeEncoder.create()
    q = cv2.resize(enc.encode(text), (300, 300), interpolation=cv2.INTER_NEAREST)
    img = np.full((600, 600), 255, np.uint8); img[150:450, 150:450] = q
    return img

def test_plan(tmp_path):
    seq = [("DOPPEL|P1", True), ("a", False), ("DOPPEL|SKIP", True), ("c", False), ("DOPPEL|P2", True), ("d", False)]
    for k, (t, is_qr) in enumerate(seq):
        img = qr_img(t) if is_qr else np.full((600, 600), 128, np.uint8)
        cv2.imwrite(str(tmp_path / f"IMG_{1000+k}.jpg"), img)
    items, warns = plan(tmp_path, ["T01", "T02", "T03"])
    got = [(tid, ps) for _, tid, ps in items]
    assert got == [("T01", "P1"), ("T03", "P1"), ("T01", "P2")]
    assert any("P2" in w for w in warns)  # short pass flagged

def test_plan_kit_v2_cards(tmp_path):
    """Kit v2 cards read DOPPEL|P1|T01-T100: the pass must still be just "P1"."""
    seq = [("DOPPEL|P1|T01-T100", True), ("a", False), ("b", False), ("DOPPEL|P5|T01-T100", True), ("c", False), ("d", False)]
    for k, (t, is_qr) in enumerate(seq):
        img = qr_img(t) if is_qr else np.full((600, 600), 128, np.uint8)
        cv2.imwrite(str(tmp_path / f"IMG_{2000+k}.jpg"), img)
    items, _ = plan(tmp_path, ["T01", "T02"])
    assert [(tid, ps) for _, tid, ps in items] == [("T01", "P1"), ("T02", "P1"), ("T01", "P5"), ("T02", "P5")]
