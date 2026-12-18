"""FR-1. Local accounts and single-process demo sessions."""

import hashlib
import hmac
import json
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path

ROLES = ("user", "pd_engineer", "admin")
PUBLIC = {("GET", "/"), ("GET", "/health"), ("POST", "/api/login")}
# Unlisted routes, including future library mutations, require admin.
ACCESS = {
    ("GET", "/api/session"): ROLES,
    ("POST", "/api/logout"): ROLES,
    ("GET", "/api/terminals"): ROLES,
    ("GET", "/api/mpn"): ROLES,
    ("POST", "/api/identify"): ROLES,
    ("GET", "/api/log/recent"): ("admin", "pd_engineer"),
    ("GET", "/api/log/check"): ("pd_engineer",),
    ("GET", "/api/log/verify"): ROLES,
    ("POST", "/api/decision"): ("pd_engineer", "admin"),
    ("POST", "/api/correction"): ("admin",),
}
TTL = 12 * 3600
LOCK_SECONDS = 300


def allowed(method: str, path: str, role: str) -> bool:
    if method == "GET" and re.fullmatch(r"/api/thumb/[^/]+/[^/]+", path):
        return role in ROLES
    return role in ACCESS.get((method, path), ("admin",))


def derive(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**17, r=8, p=1,
                          maxmem=256 * 1024**2, dklen=32)


def accounts(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def set_password(path: Path, username: str, role: str, password: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", username) or role not in ROLES or not password:
        raise ValueError("Invalid username, role or empty password")
    salt = secrets.token_bytes(16)
    users = accounts(path)
    users[username] = {"role": role, "salt": salt.hex(), "hash": derive(password, salt).hex()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(users, f)
    Path(f.name).replace(path)


class Auth:
    def __init__(self, path: Path):
        self.path = path
        self.sessions = {}
        self.failures = {}
        self.lock = threading.Lock()

    def login(self, username: str, password: str) -> str | None:
        # Serialize expensive derivations and lockout updates for the demo.
        with self.lock:
            now = time.monotonic()
            self.sessions = {k: v for k, v in self.sessions.items() if v[1] > now}
            attempts, until = self.failures.get(username, (0, 0))
            if until > now:
                return None
            if until:
                attempts = 0
            account = accounts(self.path).get(username)
            salt = bytes.fromhex(account["salt"]) if account else bytes(16)
            expected = bytes.fromhex(account["hash"]) if account else bytes(32)
            valid = hmac.compare_digest(derive(password, salt), expected)
            if not valid or not account:
                if account:
                    self.failures[username] = (attempts + 1, time.monotonic() + LOCK_SECONDS if attempts >= 4 else 0)
                return None
            self.failures.pop(username, None)
            token = secrets.token_urlsafe(32)
            self.sessions[token] = (username, time.monotonic() + TTL, account)
            return token

    def identity(self, token: str) -> dict | None:
        with self.lock:
            session = self.sessions.get(token)
        if session:
            username, expiry, record = session
            if expiry > time.monotonic() and accounts(self.path).get(username) == record:
                return {"username": username, "role": record["role"]}
            self.logout(token)
        return None

    def logout(self, token: str) -> None:
        with self.lock:
            self.sessions.pop(token, None)
