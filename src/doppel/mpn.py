"""MPN normalisation and lookup against PD's terminal list (SRS FR-2.3, FR-7.4, FR-7.6; SDS A9 step 5).

Exact match on normalised MPN (and maker if given). Near numbers (edit distance <= 2, OCR
confusions cheaper) are returned as "similar number: check", NEVER as a match.
"""
from __future__ import annotations

import re

import pandas as pd

_STRIP = re.compile(r"[\s\-\./]")
_OCR_CONFUSIONS = {frozenset("O0"), frozenset("I1"), frozenset("S5"), frozenset("B8")}


def normalise(mpn: str) -> str:
    return _STRIP.sub("", str(mpn or "").replace("\xa0", "")).upper()


def _cost(a: str, b: str) -> float:
    return 0.5 if frozenset((a, b)) in _OCR_CONFUSIONS else 1.0


def edit_distance(a: str, b: str) -> float:
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else _cost(ca, cb))))
        prev = cur
    return prev[-1]


def lookup(terminals: pd.DataFrame, mpn: str, maker: str | None = None, max_near: float = 2.0) -> dict:
    """terminals needs columns: mpn, maker, sap_no (others optional). Returns kind in
    {'empty','in_stock','maker_differs','not_found'} plus matches / near lists."""
    n = normalise(mpn)
    if not n:
        return {"kind": "empty", "query": mpn}
    t = terminals.copy()
    t["_n"] = t["mpn"].map(normalise)
    exact = t[t["_n"] == n]
    cols = [c for c in ("terminal_id", "sap_no", "mpn", "maker", "local_or_imported") if c in t.columns]
    if len(exact):
        if maker and not exact["maker"].map(normalise).str.contains(normalise(maker), regex=False).any():
            return {"kind": "maker_differs", "query": mpn, "matches": exact[cols].to_dict("records")}
        return {"kind": "in_stock", "query": mpn, "matches": exact[cols].to_dict("records")}
    t["_d"] = t["_n"].map(lambda x: edit_distance(n, x))
    near = t[t["_d"] <= max_near].sort_values("_d")
    return {"kind": "not_found", "query": mpn, "near": near[cols].to_dict("records")}
