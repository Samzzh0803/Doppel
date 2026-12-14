"""Append-only, hash-chained decision log (SDS A11, Phase 1: JSONL file instead of PostgreSQL).

h_0 = SHA-256("DOPPEL-GENESIS"); h_i = SHA-256(h_{i-1} || i || t_i || actor_i || canon(payload_i))
canon() = sorted-key JSON. References look like DPL-2026-000123 (SDS; SRS used TIS-).
Phase 2 moves this into the log_entry table with INSERT-only grants and a trigger blocking UPDATE/DELETE.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

GENESIS = hashlib.sha256(b"DOPPEL-GENESIS").hexdigest()
_lock = threading.Lock()


def canon(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash(prev: str, i: int, t: str, actor: str, payload: dict) -> str:
    return hashlib.sha256(f"{prev}|{i}|{t}|{actor}|{canon(payload)}".encode()).hexdigest()


class DecisionLog:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def _entries(self) -> list[dict]:
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def append(self, actor: str, payload: dict) -> dict:
        with _lock:
            entries = self._entries()
            i = len(entries) + 1
            prev = entries[-1]["hash"] if entries else GENESIS
            t = datetime.now(timezone.utc).isoformat()
            ref = f"DPL-{t[:4]}-{i:06d}"
            payload = {**payload, "reference": ref}
            e = {"i": i, "t": t, "actor": actor, "payload": payload, "prev": prev,
                 "hash": _hash(prev, i, t, actor, payload)}
            with open(self.path, "a") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            return e

    def verify(self) -> tuple[bool, int | None]:
        """(ok, first_bad_index)."""
        prev = GENESIS
        for e in self._entries():
            if e["prev"] != prev or e["hash"] != _hash(prev, e["i"], e["t"], e["actor"], e["payload"]):
                return False, e["i"]
            prev = e["hash"]
        return True, None
