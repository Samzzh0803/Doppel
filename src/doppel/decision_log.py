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


class AlreadyDecided(ValueError):
    """The referenced check already has a final outcome."""


class DecisionLog:
    def __init__(self, path: Path | str, archive: Path | str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.archive = Path(archive) if archive else None

    @staticmethod
    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def check(self, reference: str) -> dict | None:
        with _lock:
            return next((e["payload"] for e in self._entries()
                         if e["payload"]["reference"] == reference), None)

    def checks(self) -> list[tuple[str, dict, dict]]:
        """Current identification checks and their final decisions, newest check first."""
        with _lock:
            entries = self._entries()
        decisions = {e["payload"]["check_reference"]: e["payload"] for e in entries
                     if e["payload"].get("type") == "decision"}
        return [(e["t"], p, decisions.get(p["reference"], {}))
                for e in reversed(entries) if (p := e["payload"]).get("type") == "identify"]

    def _entries(self) -> list[dict]:
        return self._read(self.path)

    def append(self, actor: str, payload: dict) -> dict:
        with _lock:
            entries = self._entries()
            # Check and append under the same lock in the single-worker demo.
            if payload.get("type") == "decision" and any(
                e["payload"].get("type") == "decision"
                and e["payload"].get("check_reference") == payload["check_reference"]
                for e in entries
            ):
                raise AlreadyDecided("This check already has a final outcome.")
            i = len(entries) + 1
            prev = entries[-1]["hash"] if entries else GENESIS
            t = datetime.now(timezone.utc).isoformat()
            # References span sessions. Hash-chain positions remain local.
            archived = self._read(self.archive) if self.archive else []
            last = max((int(e["payload"]["reference"].rsplit("-", 1)[1])
                        for e in archived + entries), default=0)
            ref = f"DPL-{t[:4]}-{last + 1:06d}"
            payload = {**payload, "reference": ref}
            e = {"i": i, "t": t, "actor": actor, "payload": payload, "prev": prev,
                 "hash": _hash(prev, i, t, actor, payload)}
            with open(self.path, "a", encoding="utf-8") as f:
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
