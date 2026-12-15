import json
import sys

import numpy as np
import pandas as pd
import pytest

from doppel import config
from doppel.pass_eval import experiments, risk_curve, summarize
from scripts.evaluate_passes import groups_and_lookup, main


def example():
    # The withheld query is identical to its excluded library photo.
    ids = np.array(["T01", "T02", "T03", "T01", "T03", "T01", "T02", "T03"])
    passes = np.array(["P1", "P2", "P1", "P3", "P3", "P4", "P4", "P4"])
    vectors = np.array([[1, 0], [0, 1], [-1, 0], [1, 0], [-1, 0],
                        [0.6, 0.8], [0, 1], [-1, 0]], dtype=float)
    return vectors, ids, passes


def test_same_holdout_conditional_fusion_and_unknown_risk():
    frames = experiments(*example(), ["T03"], gate=0.8, temperature=0.2)
    for frame in frames.values():
        assert frame.known.tolist() == [True, True, False]
        assert "T03" not in set(frame.top1) | set(frame.top2)
    before, after = frames["B_first"], frames["B_fused"]
    assert not before.correct[0] and after.correct[0]
    assert after.used.tolist() == [True, False, False]
    assert after.confidence[1] == before.confidence[1]
    stats = summarize(after)
    assert stats["r1_n"] == 2 and stats["resolved_correct_k"] == 1
    assert stats["sim_wrong_all_k"] == 1 and stats["sim_unknown_abstain_k"] == 0
    assert summarize(after[~after.known])["r1"] is None


def test_no_p3_leak_into_first_view():
    x, ids, passes = example()
    x[3] = x[5]
    frames = experiments(x, ids, passes, ["T03"], gate=1, temperature=0.2)
    assert frames["A"].correct[0]
    assert not frames["B_first"].correct[0]
    assert frames["B_fused"].asked[1] and not frames["B_fused"].used[1]


def test_reject_duplicate_and_unavailable_queries():
    x, ids, passes = example()
    with pytest.raises(ValueError):
        experiments(x, ids, passes, ["T04"], gate=0.5, temperature=0.2)
    passes[3] = "P1"
    with pytest.raises(ValueError):
        experiments(x, ids, passes, [], gate=0.5, temperature=0.2)


def test_curve_groups_ties_and_counts_unknown_errors():
    curve = risk_curve(pd.DataFrame({"confidence": [0.4, 0.9, 0.9], "correct": [False, True, False]}))
    assert curve.answered.tolist() == [2, 3]
    assert curve.wrong.tolist() == [1, 2]


def test_aliases_and_duplicate_typed_numbers():
    meta = pd.DataFrame({"terminal_id": ["T01", "T02", "T03", "T04"],
                         "mpn": ["XY-1/XY-2", "XY-3", "XY-3", "AB-4"]})
    groups, result = groups_and_lookup(meta, 2, {"T04"})
    assert groups == [{"T01", "T02", "T03"}]
    assert result == {"T01": "T01"}


def test_report_excludes_holds_and_keeps_provisional_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "TERMINALS_CSV", tmp_path / "metadata.csv")
    terms = [f"T{i:02}" for i in range(1, 24)]
    pd.DataFrame({"terminal_id": terms, "mpn": [f"XY-{i}" for i in range(23)]}).to_csv(
        config.TERMINALS_CSV, index=False)
    records = [(t, p, t+p, "active") for t in terms for p in ("P1", "P3", "P4")]
    records.append(("T01", "P2", "unused", "hold"))
    frame = pd.DataFrame(records, columns=["slot", "pass", "source", "status"])
    frame.to_csv(tmp_path / "session2_mapping.csv", index=False)
    frame.assign(strip_state="full").to_csv(tmp_path / "strip_state.csv", index=False)
    frame.assign(view="flat_P2").to_csv(tmp_path / "p3_views.csv", index=False)
    archive = tmp_path / "input.npz"
    active = frame.iloc[:-1]
    np.savez(archive, model_id=config.MODEL_ID, ids=active.slot.to_numpy(dtype=str),
             passes=active["pass"].to_numpy(dtype=str), concat=np.repeat(np.eye(23), 3, axis=0))
    split = tmp_path / "split.json"
    split.write_text(json.dumps(terms[:20]))
    monkeypatch.setattr(sys, "argv", ["evaluate_passes", str(archive), "--held-out", str(split),
                                      "--out", str(tmp_path), "--gate", "0.5", "--series-prefix", "2"])
    main()
    report = pd.read_csv(tmp_path / "summary.csv")
    assert report.loc[report.group == "provisional_p3_profile=flat", "known_n"].tolist() == [3]*3
    assert report.loc[report.group == "provisional_query_strip=full", "unknown_n"].tolist() == [20]*3
