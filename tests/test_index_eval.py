"""Retrieval + evaluation on synthetic vectors (no model needed)."""
import numpy as np
from doppel.embed import l2
from doppel.evaluate import closed_set_eval, open_set_eval, pick_threshold, risk_coverage, wilson
from doppel.index import LibraryIndex

rng = np.random.default_rng(0)
centres = l2(rng.normal(size=(10, 32)))
def views(noise, n=2):
    ids = np.repeat([f"T{i+1:02d}" for i in range(10)], n)
    return l2(np.repeat(centres, n, 0) + noise * rng.normal(size=(10 * n, 32))), ids

def test_closed_set_perfect_when_noise_small():
    g, gi = views(0.01); q, qi = views(0.01, 1)
    m, res, _, _ = closed_set_eval(q, qi, g, gi)
    assert m["Recall@1"] == 1.0 and m["n_terminals"] == 10 and len(res) == 10

def test_index_search_and_advisory():
    g, gi = views(0.05)
    idx = LibraryIndex(g, gi)
    r = idx.search(centres[3])[0]
    assert r["candidates"][0]["terminal_id"] == "T04" and len(r["candidates"]) == 3
    assert r["calibrated"] is False and r["decision"] == "advisory"  # never "match" without a threshold
    idx.threshold = 1.1
    assert idx.search(centres[3])[0]["decision"] == "no_verified_match"

def test_index_roundtrip(tmp_path):
    g, gi = views(0.05)
    LibraryIndex(g, gi, threshold=0.5).save(tmp_path / "i.npz")
    j = LibraryIndex.load(tmp_path / "i.npz")
    assert j.threshold == 0.5 and len(j.terminals) == 10

def test_open_set_and_threshold():
    g, gi = views(0.05); q, qi = views(0.3, 1)
    df = open_set_eval(q, qi, g, gi, n_out=2, n_folds=5)
    assert (~df.in_library).sum() == 10
    rc = risk_coverage(df)
    assert pick_threshold(rc, 0.02, n_cal=20) is None  # too few checks to certify 2%

def test_wilson():
    lo, hi = wilson(8, 10)
    assert 0.4 < lo < 0.6 and hi > 0.9

def test_embeddings_roundtrip_with_paths(tmp_path):
    from pathlib import Path
    from doppel.embed import load_embeddings, save_embeddings
    e = {"cls": np.eye(2, dtype=np.float32)}
    save_embeddings(tmp_path / "e.npz", ["T01", "T02"], ["P1", "P1"], [Path("a.jpg"), Path("b.jpg")], e, "m")
    z = load_embeddings(tmp_path / "e.npz")
    assert z["paths"].tolist() == ["a.jpg", "b.jpg"] and str(z["model_id"]) == "m"
