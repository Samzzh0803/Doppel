import numpy as np

from doppel.index import LibraryIndex
from doppel.library import View, build_library, coverage, session_records
from scripts.select_holdout import select


def test_approved_only_and_frozen_set(tmp_path):
    ids = ["T01", "T02", "T03", "T04", "T05", "T06", "T07"]
    passes = ["P1", "P2", "P3", "P1", "P4", "P2", "P3"]
    rows = [{"slot": t, "pass": p, "status": "active", "view": "side" if t in {"T03", "T07"} else "flat_P2"}
            for t, p in zip(ids, passes)]
    frozen = {"T06"}
    records = session_records(rows, frozen, {"T03"})
    assert records[2].view == View.EDGE and records[-1].view == View.FLAT
    assert records[2].approval_basis == "identity sign-off T4, 2026-12-15"
    assert all(p.view_provisional and not p.pd_verified for p in records)
    assert records[3].approval_basis is None
    assert records[3].status == "pending"
    records[0].status = "pending"
    records[1].status = "rejected"
    z = dict(ids=np.array(ids), passes=passes, concat=np.eye(7), model_id="fake")
    idx = build_library(z, records, frozen, "concat")
    path = tmp_path / "index.npz"
    idx.save(path)
    loaded = LibraryIndex.load(path)
    assert loaded.library_version == 1
    assert loaded.ids.tolist() == ["T03", "T07"]
    assert all(p["status"] == "approved" for p in loaded.photos)
    assert coverage(loaded, "T03")["approved_views"] == ["side_on_edge"]
    assert len(coverage(loaded, "T02")["missing_views"]) == 6


def test_seeded_holdout_uses_only_active_p4(tmp_path):
    path = tmp_path / "map.csv"
    rows = [f"T{i:02d},P4,active" for i in range(25)]
    for order in (rows, rows[::-1]):
        path.write_text("slot,pass,status\nT80,P4,held\nT81,P3,active\n" + "\n".join(order))
        result = select(path)
        assert len(result) == 20 and set(result) <= {r[:3] for r in rows}
        if order is rows:
            expected = result
        assert result == expected
