"""Console sign-in: one administrator account, password hashing, sessions.

- Passwords are hashed with PBKDF2-SHA256 (600,000 iterations) and a random salt.
- Sessions are random 256-bit tokens in an HttpOnly, SameSite=Strict cookie,
  held in memory, expiring after 12 hours of inactivity. Restarting the gateway
  signs everyone out.
- First-run setup needs a one-time code printed in the gateway log, so whoever
  reaches the console first cannot claim it.
- Repeated failed sign-ins from one address are slowed down.

Reset a forgotten password from the server:  python -m humboldt.auth --config config/example.yaml
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

ITERATIONS = 600_000
SESSION_TTL_S = 12 * 3600
MIN_PASSWORD = 10
COOKIE = "humboldt_session"


def auth_path(config_path: str | None) -> Path | None:
    if not config_path:
        return None
    p = Path(config_path)
    return p.with_name(f".{p.stem}.auth.json")


def _hash(password: str, salt: bytes, iterations: int = ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations).hex()


def check_password_rules(username: str, password: str) -> str | None:
    if not username or len(username) > 64 or not username.replace("-", "").replace("_", "").replace(".", "").replace("@", "").isalnum():
        return "Use a username of letters, digits, and . _ - @ only."
    if len(password) < MIN_PASSWORD:
        return f"Use a password of at least {MIN_PASSWORD} characters."
    if password.lower() == username.lower():
        return "The password can't be the same as the username."
    return None


class AuthStore:
    def __init__(self, path: Path | None):
        self.path = path
        self.user: dict | None = None
        self.sessions: dict[str, tuple[str, float]] = {}
        self.failures: dict[str, tuple[int, float]] = {}
        self.setup_code: str | None = None
        if path and path.exists():
            self.user = json.loads(path.read_text())
        if not self.user:
            self.setup_code = f"{secrets.randbelow(10**4):04d}-{secrets.randbelow(10**4):04d}"

    @property
    def configured(self) -> bool:
        return self.user is not None

    def set_user(self, username: str, password: str) -> None:
        salt = secrets.token_bytes(16)
        self.user = {"username": username, "salt": salt.hex(), "iterations": ITERATIONS,
                     "hash": _hash(password, salt)}
        self.setup_code = None
        if self.path:
            self.path.write_text(json.dumps(self.user))
            os.chmod(self.path, 0o600)

    def verify(self, username: str, password: str) -> bool:
        if not self.user:
            return False
        want = self.user["hash"]
        got = _hash(password, bytes.fromhex(self.user["salt"]), self.user.get("iterations", ITERATIONS))
        return hmac.compare_digest(want, got) and hmac.compare_digest(username, self.user["username"])

    # ---- throttling
    def wait_s(self, ip: str) -> float:
        n, until = self.failures.get(ip, (0, 0.0))
        return max(0.0, until - time.time())

    def record_failure(self, ip: str) -> None:
        n, _ = self.failures.get(ip, (0, 0.0))
        n += 1
        delay = 0 if n < 5 else min(300, 2 ** (n - 4) * 5)
        self.failures[ip] = (n, time.time() + delay)

    def clear_failures(self, ip: str) -> None:
        self.failures.pop(ip, None)

    # ---- sessions
    def new_session(self) -> str:
        token = secrets.token_urlsafe(32)
        self.sessions[token] = (self.user["username"], time.time() + SESSION_TTL_S)
        return token

    def check_session(self, token: str | None) -> str | None:
        if not token or token not in self.sessions:
            return None
        user, exp = self.sessions[token]
        if exp < time.time():
            self.sessions.pop(token, None)
            return None
        self.sessions[token] = (user, time.time() + SESSION_TTL_S)
        return user

    def end_session(self, token: str | None) -> None:
        self.sessions.pop(token or "", None)

    def end_all_sessions(self) -> None:
        self.sessions.clear()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Set or reset the console username and password.")
    ap.add_argument("--config", default="config/example.yaml")
    a = ap.parse_args(argv)
    store = AuthStore(auth_path(a.config))
    username = input(f"Username [{store.user['username'] if store.user else 'admin'}]: ").strip() or \
        (store.user["username"] if store.user else "admin")
    while True:
        pw = getpass.getpass("New password: ")
        err = check_password_rules(username, pw)
        if err:
            print(err)
            continue
        if getpass.getpass("Repeat it: ") != pw:
            print("The passwords don't match.")
            continue
        break
    store.set_user(username, pw)
    print(f"Saved. Restart the gateway to sign out existing sessions.")


if __name__ == "__main__":
    main()
