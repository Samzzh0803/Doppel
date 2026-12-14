"""Evaluate retrieval from saved embeddings (SDS A12, Phase 1).

Real mode (needs P3/P4):  library = P1,P2(,P5); test = P3,P4. This is the number you may report.
Provisional mode (only P1/P2 exist):  runs two stand-ins and labels them clearly:
  cross_face   query P2 vs library P1 (and P1 vs P2). Pessimistic: opposite faces of the part.
  self_check   library = P1+P2, query = the same photos -> must be 100%; only proves the pipeline runs.
Neither stand-in is a real accuracy estimate. Do not put them on a slide as "accuracy".

Usage: python scripts/run_eval.py results/emb_<...>.npz [--variant concat] [--provisional]
Writes results/eval_<mode>_<variant>.json and results/confusions_<variant>.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.embed import load_embeddings  # noqa: E402
from doppel.evaluate import closed_set_eval, confusions, open_set_eval, risk_coverage  # noqa: E402


def run(E, ids, gmask, qmask, label):
    m, res, _, _ = closed_set_eval(E[qmask], ids[qmask], E[gmask], ids[gmask])
    m["mode"] = label
    return m, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("--variant", default=config.DEFAULT_VARIANT, choices=config.EMBED_VARIANTS)
    ap.add_argument("--provisional", action="store_true")
    a = ap.parse_args()
    z = load_embeddings(a.npz)
    E, ids, passes = z[a.variant], z["ids"], z["passes"]
    lib = np.isin(passes, config.LIBRARY_PASSES)
    qry = np.isin(passes, config.QUERY_PASSES)
    out = {"model_id": str(z["model_id"]), "variant": a.variant, "npz": a.npz.name, "results": []}
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if qry.any() and not a.provisional:
        m, res = run(E, ids, lib, qry, "real: library P1/P2 vs test P3/P4")
        out["results"].append(m)
        confusions(res).to_csv(config.RESULTS_DIR / f"confusions_{a.variant}.csv", index=False)
        os_df = open_set_eval(E[qry], ids[qry], E[lib], ids[lib])
        rc = risk_coverage(os_df)
        rc.to_csv(config.RESULTS_DIR / f"risk_coverage_{a.variant}.csv", index=False)
        out["open_set_rows"] = int(len(os_df))
        tag = "real"
    else:
        print("PROVISIONAL: no P3/P4 test photos. Numbers below are NOT accuracy estimates.")
        p1, p2 = passes == "P1", passes == "P2"
        for g, q, lab in [(p1, p2, "cross_face: library P1, query P2"),
                          (p2, p1, "cross_face: library P2, query P1")]:
            if g.any() and q.any():
                m, res = run(E, ids, g, q, lab)
                out["results"].append(m)
                confusions(res).to_csv(config.RESULTS_DIR / f"confusions_{a.variant}_provisional.csv", index=False)
        m, _ = run(E, ids, lib, lib, "self_check (pipeline test only, must be 1.0)")
        out["results"].append(m)
        tag = "provisional"
    for m in out["results"]:
        print(json.dumps(m))
    (config.RESULTS_DIR / f"eval_{tag}_{a.variant}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
