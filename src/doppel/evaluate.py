"""Evaluation (SDS A12) and calibration helpers (SDS A7, simplified for Phase 1).

Rules that keep numbers honest:
  * Library (gallery) and test (query) photos must come from different passes/sessions.
  * Report n (queries, terminals) next to every metric. With 41 terminals, intervals are wide.
  * Calibration fitted on the same queries it is tested on is ILLUSTRATIVE ONLY; say so.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .index import softmax, terminal_scores


def closed_set_eval(q_emb, q_ids, g_emb, g_ids):
    """Every query terminal is in the library. Returns (metrics, per-query table, score matrix, terminals)."""
    q_ids, g_ids = np.asarray(q_ids), np.asarray(g_ids)
    terminals = np.array(sorted(set(g_ids.tolist())))
    S = terminal_scores(q_emb, g_emb, g_ids, terminals)
    order = np.argsort(-S, axis=1)
    ranked = terminals[order]
    rank_true = np.array([np.where(r == t)[0][0] + 1 if t in r else len(r) + 1 for r, t in zip(ranked, q_ids)])
    top = lambda k: ranked[:, k] if ranked.shape[1] > k else np.array([""] * len(ranked))  # noqa: E731
    res = pd.DataFrame({
        "true": q_ids, "top1": top(0), "top2": top(1), "top3": top(2),
        "s1": S[np.arange(len(S)), order[:, 0]],
        "s2": S[np.arange(len(S)), order[:, 1]] if S.shape[1] > 1 else np.nan,
        "rank_true": rank_true,
    })
    n = len(q_ids)
    r1 = float((rank_true <= 1).mean())
    metrics = {
        "Recall@1": r1, "Recall@1_95CI": wilson(int(round(r1 * n)), n),
        "Recall@3": float((rank_true <= 3).mean()),
        "MRR": float((1 / rank_true).mean()),
        "n_queries": int(n), "n_terminals": int(len(terminals)),
    }
    return metrics, res, S, terminals


def confusions(res: pd.DataFrame) -> pd.DataFrame:
    """Terminal pairs mixed up at top-1: the look-alike pairs to show PD (SRS O-2)."""
    wrong = res[res.true != res.top1]
    return wrong.groupby(["true", "top1"]).size().sort_values(ascending=False).rename("count").reset_index()


def fit_temperature(S: np.ndarray, true_idx: np.ndarray, grid=np.geomspace(0.005, 1.0, 200)) -> float:
    """Softmax temperature minimising NLL. In-sample with few terminals: illustrative only."""
    best_T, best_nll = None, math.inf
    for T in grid:
        P = softmax(S, T)
        nll = -np.log(P[np.arange(len(P)), true_idx] + 1e-12).mean()
        if nll < best_nll:
            best_T, best_nll = float(T), nll
    return best_T


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (SRS NFR-P6 target <= 0.05)."""
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def open_set_eval(q_emb, q_ids, g_emb, g_ids, n_out: int = 2, n_folds: int = 20, seed: int = 0) -> pd.DataFrame:
    """Leave-terminals-out: hide n_out terminals from the library; their queries should abstain.
    Returns one row per (fold, query): top-1 score, in_library flag, and whether a Match would be correct."""
    rng = np.random.default_rng(seed)
    q_ids, g_ids = np.asarray(q_ids), np.asarray(g_ids)
    terms = np.array(sorted(set(g_ids.tolist())))
    rows = []
    for f in range(n_folds):
        out = rng.choice(terms, size=min(n_out, len(terms) - 1), replace=False)
        keep = ~np.isin(g_ids, out)
        lib_terms = np.array(sorted(set(g_ids[keep].tolist())))
        S = terminal_scores(q_emb, g_emb[keep], g_ids[keep], lib_terms)
        j = S.argmax(1)
        for i in range(len(q_ids)):
            in_lib = q_ids[i] not in out
            rows.append({"fold": f, "true": q_ids[i], "in_library": in_lib, "top1": lib_terms[j[i]],
                         "s1": float(S[i, j[i]]), "match_correct": bool(in_lib and lib_terms[j[i]] == q_ids[i])})
    return pd.DataFrame(rows)


def risk_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """For each candidate threshold: share answered (coverage) and wrong Matches as a share of ALL checks (risk)."""
    th = np.unique(df.s1.values)
    out = []
    for t in th:
        ans = df.s1 >= t
        out.append({"threshold": float(t), "coverage": float(ans.mean()),
                    "risk_all": float((ans & ~df.match_correct).mean()),
                    "risk_among_matches": float((ans & ~df.match_correct).sum() / max(ans.sum(), 1))})
    return pd.DataFrame(out)


def pick_threshold(rc: pd.DataFrame, r_star: float, n_cal: int) -> float | None:
    """Smallest threshold whose finite-sample-corrected risk is <= r* (conformal risk control form, SDS A7).
    Returns None when n_cal is too small to certify r* at all (n >= 1/r* - 1 needed)."""
    if n_cal < (1 / r_star - 1):
        return None
    ok = rc[(n_cal / (n_cal + 1)) * rc.risk_all + 1 / (n_cal + 1) <= r_star]
    return float(ok.threshold.min()) if len(ok) else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))
