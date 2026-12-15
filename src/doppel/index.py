"""The library: stored vectors of enrolled terminals + nearest-terminal search.

Enrolling a terminal = adding its photo vectors. No retraining. Numpy brute force is
fine up to tens of thousands of vectors (3,000 terminals x 5 views); FAISS only if needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config


def terminal_scores(q: np.ndarray, g: np.ndarray, g_ids: np.ndarray, terminals: np.ndarray) -> np.ndarray:
    """(n_query, n_terminals): cosine score per terminal = best match over its library views."""
    sims = q @ g.T
    out = np.full((len(q), len(terminals)), -1.0, dtype=np.float32)
    for j, t in enumerate(terminals):
        m = g_ids == t
        if m.any():
            out[:, j] = sims[:, m].max(axis=1)
    return out


def softmax(S: np.ndarray, T: float) -> np.ndarray:
    z = S / T
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


@dataclass
class LibraryIndex:
    vectors: np.ndarray          # (n_views, d), L2-normalised
    ids: np.ndarray              # (n_views,) terminal id per view
    variant: str = config.DEFAULT_VARIANT
    model_id: str = config.MODEL_ID
    temperature: float = 0.05    # set from calibration; placeholder until fitted
    threshold: float | None = None  # top-1 score below this -> "No verified match"

    library_version: int | None = None
    photos: list[dict] = field(default_factory=list)

    @property
    def terminals(self) -> np.ndarray:
        return np.array(sorted(set(self.ids.tolist())))

    def add(self, vectors: np.ndarray, ids) -> None:
        self.vectors = np.concatenate([self.vectors, vectors])
        self.ids = np.concatenate([self.ids, np.asarray(ids)])

    def search(self, q: np.ndarray, k: int = config.TOP_K) -> list[dict]:
        """For each query vector: top-k terminals with score + confidence, and a decision."""
        terms = self.terminals
        S = terminal_scores(np.atleast_2d(q), self.vectors, self.ids, terms)
        P = softmax(S, self.temperature)
        out = []
        for s_row, p_row in zip(S, P):
            order = np.argsort(-s_row)[:k]
            cands = [{"terminal_id": str(terms[j]), "score": float(s_row[j]), "confidence": float(p_row[j])}
                     for j in order]
            # No fitted threshold -> "advisory": ranked candidates only, never "match" (SDS A7).
            if self.threshold is None:
                decision = "advisory"
            else:
                decision = "match" if cands[0]["score"] >= self.threshold else "no_verified_match"
            out.append({"decision": decision, "candidates": cands,
                        "threshold": self.threshold, "calibrated": self.threshold is not None})
        return out

    def save(self, path: Path | str) -> None:
        np.savez(path, snapshot=json.dumps([self.library_version, self.photos]),
                 vectors=self.vectors, ids=self.ids, variant=self.variant, model_id=self.model_id,
                 temperature=self.temperature, threshold=np.nan if self.threshold is None else self.threshold)

    @classmethod
    def load(cls, path: Path | str) -> "LibraryIndex":
        z = np.load(path, allow_pickle=False)
        version, photos = json.loads(str(z["snapshot"])) if "snapshot" in z else (None, [])
        thr = float(z["threshold"])
        return cls(library_version=version, photos=photos,
                   vectors=z["vectors"], ids=z["ids"], variant=str(z["variant"]), model_id=str(z["model_id"]),
                   temperature=float(z["temperature"]), threshold=None if np.isnan(thr) else thr)
