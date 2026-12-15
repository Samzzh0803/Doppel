"""A12 advisory experiments with an explicit identity holdout and provisional subgroups.

Usage: python scripts/evaluate_passes.py results/t5/tight.npz --held-out results/t5/held_out.json
  --gate 0.5 --series-prefix 6 --out results/t5/tight_concat
The gate is a sensitivity experiment only. No model, index or calibration is saved.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config  # noqa: E402
from doppel.data import load_terminals  # noqa: E402
from doppel.embed import load_embeddings  # noqa: E402
from doppel.evaluate import wilson  # noqa: E402
from doppel.index import LibraryIndex  # noqa: E402
from doppel.mpn import normalise  # noqa: E402
from doppel.pass_eval import experiments, risk_curve, summarize  # noqa: E402


def groups_and_lookup(meta: pd.DataFrame, prefix: int, held: set[str]):
    """Construct local prefix cohorts and a typed-number ceiling without exporting MPNs."""
    aliases = {}
    series = defaultdict(set)
    enrolled = defaultdict(set)
    for row in meta.itertuples():
        keys = sorted({normalise(x) for x in row.mpn.split("/") if normalise(x)})
        aliases[row.terminal_id] = keys
        for key in keys:
            if len(key) >= prefix:
                series[key[:prefix]].add(row.terminal_id)
            if row.terminal_id not in held:
                enrolled[key].add(row.terminal_id)
    cohorts = [members for _, members in sorted(series.items()) if len(members) > 1]
    # Conservative: only count a unique response when every alias gives the same singleton.
    lookup = {}
    for tid, keys in aliases.items():
        hits = [enrolled[k] for k in keys]
        if hits and all(len(v) == 1 and v == hits[0] for v in hits):
            lookup[tid] = next(iter(hits[0]))
    return cohorts, lookup


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--held-out", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--series-prefix", type=int, required=True)
    ap.add_argument("--gate", type=float, required=True)
    ap.add_argument("--temperature", type=float, default=LibraryIndex.temperature)
    ap.add_argument("--variant", choices=config.EMBED_VARIANTS, default=config.DEFAULT_VARIANT)
    a = ap.parse_args()
    z = load_embeddings(a.archive)
    held = set(json.loads(a.held_out.read_text(encoding="utf8")))
    if len(held) != 20:
        ap.error("Session evaluation requires exactly 20 distinct held-out identities")
    meta = load_terminals()
    if meta is None or set(z["ids"]) != set(meta.terminal_id) or a.series_prefix < 1:
        ap.error("Expected matching roster and a positive series prefix length")
    if str(z["model_id"]) != config.MODEL_ID:
        ap.error("Unexpected embedding model. Check for fallback.")
    mapping = pd.read_csv(config.DATA_DIR / "session2_mapping.csv")
    active = mapping[mapping.status == "active"]
    expected = set(zip(active.slot, active["pass"]))
    if len(expected) != len(active) or expected != set(zip(z["ids"], z["passes"])):
        ap.error("Embedding rows differ from the signed-off manifest")
    series, lookup = groups_and_lookup(meta, a.series_prefix, held)
    strip = pd.read_csv(config.RESULTS_DIR / "strip_state.csv").set_index("source").strip_state
    pose = pd.read_csv(config.RESULTS_DIR / "p3_views.csv").set_index("source")["view"]
    annotations = {}
    for ps, tags, col in [("P4", strip, "query_strip"), ("P3", strip, "p3_strip"), ("P3", pose, "pose")]:
        rows = active[active["pass"] == ps].set_index("slot")
        annotations[col] = rows.source.map(tags)
        if annotations[col].isna().any():
            ap.error(f"Missing {col} annotations")
    frames = experiments(z[a.variant], z["ids"], z["passes"], held,
                         gate=a.gate, temperature=a.temperature)
    a.out.mkdir(parents=True, exist_ok=True)
    totals, curves = [], []
    for stage, frame in frames.items():
        for col, labels in annotations.items():
            frame[col] = frame.true.map(labels).fillna("unavailable")
        frame["p3_profile"] = frame.pose.str.replace(r"^flat_.*", "flat", regex=True)
        frame["mpn_result"] = frame.true.map(lookup)
        frame.to_csv(a.out / f"{stage}_queries.csv", index=False)
        subsets = [("all", frame)]
        for col in ("query_strip", "p3_strip", "pose", "p3_profile"):
            subsets.extend((f"provisional_{col}={value}", sub) for value, sub in frame.groupby(col))
        subsets.extend((f"series_{i:02}", frame[frame.true.isin(members)])
                       for i, members in enumerate(series, 1))
        for group, sub in subsets:
            summary = summarize(sub)
            summary.update(stage=stage, group=group, mpn_unique_n=int(sub.mpn_result.notna().sum()),
                           mpn_correct_n=int((sub.mpn_result == sub.true).sum()),
                           mpn_wrong_n=int((sub.mpn_result.notna() & (sub.mpn_result != sub.true)).sum()))
            # Typed numbers are supplied from the sheet, not measured OCR output.
            k = int((sub.mpn_result == sub.true).sum())
            n = int(sub.known.sum())
            summary["mpn_known_ci95"] = wilson(k, n) if n else None
            totals.append(summary)
            if len(sub):
                curves.append(risk_curve(sub).assign(stage=stage, group=group))
    pd.DataFrame(totals).to_csv(a.out / "summary.csv", index=False)
    pd.concat(curves).to_csv(a.out / "risk_coverage.csv", index=False)
    settings = dict(model=str(z["model_id"]), variant=a.variant, held=sorted(held),
                    temperature=a.temperature, illustrative_gate=a.gate, prefix_length=a.series_prefix,
                    advisory=True, limits="Same day, lamp and pieces. Upper bound. Provisional strip and pose.")
    (a.out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
