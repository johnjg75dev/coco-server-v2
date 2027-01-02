"""Cookie-session auth for the browser UI.

The X-API-Key/Bearer path remains the machine credential for scripts and the
CLI. Browsers instead log in once with a username and password and receive an
httpOnly SameSite=Lax session cookie; the UI stores nothing secret locally.
Session tokens are stored server-side as SHA-256 hashes.

When the users table is empty the very first login creates the admin account
(one-time setup, no secrets in deploy config); afterwards setup is closed.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

SESSION_COOKIE = "cs_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600
_PBKDF2_ITERATIONS = 260_000


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS
    )
    return f"pbkdf2${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iterations, salt_hex, digest_hex = stored.split("$", 3)
        if algo != "pbkdf2":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
