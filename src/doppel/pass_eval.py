"""A12 one-view and conditional two-view experiments. Never sets app thresholds."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .evaluate import ece, wilson
from .index import softmax, terminal_scores


def _rank(scores: np.ndarray, terms: np.ndarray, truth: np.ndarray, temperature: float) -> pd.DataFrame:
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = terms[order]
    confidence = softmax(scores, temperature).max(axis=1)
    result = pd.DataFrame({
        "true": truth, "known": np.isin(truth, terms),
        "confidence": confidence, "similarity": scores.max(axis=1),
        "correct": ranked[:, 0] == truth,
        "in_top3": (ranked[:, :3] == truth[:, None]).any(axis=1),
    })
    for i in range(min(3, len(terms))):
        result[f"top{i+1}"] = ranked[:, i]
    return result


def experiments(
    vectors: np.ndarray, ids: np.ndarray, passes: np.ndarray, held_out: Iterable[str],
    *, temperature: float, gate: float,
) -> dict[str, pd.DataFrame]:
    """Keep the same P4 queries and withheld identities in A and both B stages.

    The gate simulates a request for P3. Average the two per-terminal cosine
    scores only for uncertain queries. Never add the B query views to its gallery.
    """
    if not (0 < gate <= 1 and temperature > 0):
        raise ValueError("Invalid simulation settings")
    if len(ids) != len(passes) or len(ids) != len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding rows")
    if len(set(zip(ids, passes))) != len(ids):
        raise ValueError("Expected one photo per identity and pass")
    held = set(held_out)
    q = passes == "P4"
    truth = ids[q]
    if not len(truth) or not held.issubset(set(truth)):
        raise ValueError("Every withheld identity must have a P4 query")
    available = ~np.isin(ids, list(held))
    base = available & np.isin(passes, ["P1", "P2"])
    terms = np.unique(ids[base])
    if not len(terms) or set(terms) != set(ids[available]):
        raise ValueError("Missing first-view gallery identity")

    def score(x: np.ndarray, gallery: np.ndarray) -> np.ndarray:
        return terminal_scores(x, vectors[gallery], ids[gallery], terms)

    first = score(vectors[q], base)
    a = _rank(score(vectors[q], base | (available & (passes == "P3"))), terms, truth, temperature)
    before = _rank(first, terms, truth, temperature)
    extra = {t: i for i, t in enumerate(ids) if passes[i] == "P3"}
    ask = before.confidence.to_numpy() < gate
    used = ask & np.isin(truth, list(extra))
    fused = first.copy()
    if used.any():
        second = vectors[[extra[t] for t in truth[used]]]
        fused[used] = (first[used] + score(second, base)) / 2
    after = _rank(fused, terms, truth, temperature)
    for frame in (a, before, after):
        frame["would_answer"] = frame.confidence >= gate
    after["asked"] = ask
    after["used"] = used
    after["resolved_correct"] = used & after.would_answer & after.correct
    after["resolved_wrong"] = used & after.would_answer & ~after.correct
    return {"A": a, "B_first": before, "B_fused": after}


def summarize(frame: pd.DataFrame) -> dict:
    """Closed-set recall uses known queries. All-check risk includes unknowns."""
    known = frame[frame.known]
    answered = frame[frame.would_answer]
    unknown = frame[~frame.known]
    wrong = int((~answered.correct).sum())
    out = {"n": len(frame), "known_n": len(known), "unknown_n": len(unknown),
           "ece_10": ece(frame.confidence.to_numpy(), frame.correct.to_numpy()) if len(frame) else None}

    def fraction(name: str, k: int, n: int) -> None:
        out[name + "_k"] = int(k)
        out[name + "_n"] = n
        out[name] = float(k / n) if n else None
        out[name + "_ci95"] = wilson(int(k), int(n)) if n else None

    fraction("r1", known.correct.sum(), len(known))
    fraction("r3", known.in_top3.sum(), len(known))
    fraction("sim_coverage", len(answered), len(frame))
    fraction("sim_wrong_all", wrong, len(frame))
    fraction("sim_wrong_answered", wrong, len(answered))
    fraction("sim_unknown_abstain", (~unknown.would_answer).sum(), len(unknown))
    if "asked" in frame:
        out["requested_n"] = int(frame.asked.sum())
        out["second_view_n"] = int(frame.used.sum())
        fraction("resolved_correct", frame.resolved_correct.sum(), int(frame.asked.sum()))
        fraction("resolved_wrong", frame.resolved_wrong.sum(), int(frame.asked.sum()))
    return out


def risk_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """Sweep the confidence gate on fixed predictions, grouping tied scores."""
    bins = frame.groupby("confidence", sort=True).correct.agg(["size", "sum"]).iloc[::-1]
    counts = bins.cumsum()
    counts["n"] = len(frame)
    counts["wrong"] = counts["size"] - counts["sum"]
    counts["coverage"] = counts["size"] / len(frame)
    counts["risk_all"] = counts.wrong / len(frame)
    counts["risk_answered"] = counts.wrong / counts["size"]
    return counts.rename(columns={"size": "answered", "sum": "correct"}).reset_index()
