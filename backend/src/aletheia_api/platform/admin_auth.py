"""Admin sign-in (FR-ADM-01): one account from the environment, argon2 hash, 8-hour signed cookie.

* **One account.** ``ADMIN_USERNAME`` and ``ADMIN_PASSWORD_HASH`` (an argon2id hash, never the password).
  With no hash configured, sign-in is impossible. With no ``SESSION_SECRET`` no cookie can be issued.
* **The check never short-cuts.** The password is verified even when the user name is wrong, and the user
  name is compared in constant time, so the answer and its timing do not tell which part was wrong.
* **Lockout.** 5 failed sign-ins within 10 minutes from one IP block that IP for 15 minutes, counted from the
  last failure. Blocked attempts are refused without being counted, so the block cannot be extended by
  hammering. The IP is stored only as a daily salted hash (NFR-PRIV-01); rows are deleted after a day.
* **Cookie.** ``aletheia_admin`` holds a signed, time-stamped token (itsdangerous), HTTP-only, SameSite=Lax,
  Secure by setting, valid 8 hours. Signing out clears it. The token is stateless, so it cannot be revoked
  before it expires; the secret changing signs everyone out.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import logging
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Request, Response
from itsdangerous import BadSignature, URLSafeTimedSerializer

from aletheia_api.platform.errors import DEFAULT_MESSAGES, ApiError, ErrorCode
from aletheia_api.retrieval.models import RetrievalError

logger = logging.getLogger(__name__)

COOKIE_NAME = "aletheia_admin"
SESSION_SECONDS = 8 * 3600
MAX_FAILURES = 5
FAILURE_WINDOW = datetime.timedelta(minutes=10)
BLOCK_DURATION = datetime.timedelta(minutes=15)
_SALT = "aletheia-admin-session"
_hasher = PasswordHasher()


def password_hash_for(app_env: str, password_hash: str, dev_password: str) -> str:
    """The argon2 hash that sign-in checks.

    With ``APP_ENV=development`` and an ``ADMIN_DEV_PASSWORD``, that plain password is hashed here at
    startup and used instead of ``ADMIN_PASSWORD_HASH`` (local development only). In production the plain
    password is ignored and only the hash counts.
    """
    if app_env == "development" and dev_password:
        logger.warning("admin_dev_password_in_use")
        return _hasher.hash(dev_password)
    return password_hash


class LoginAttempts(Protocol):
    def failures_since(self, ip_hash: str, since: datetime.datetime) -> list[datetime.datetime]: ...

    def record(self, ip_hash: str, success: bool) -> None: ...


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


@dataclass(frozen=True, slots=True)
class AdminUser:
    username: str


class AdminAuth:
    def __init__(
        self,
        attempts: LoginAttempts,
        username: str,
        password_hash: str,
        secret: str,
        clock: Callable[[], datetime.datetime] = _utc_now,
        secure_cookie: bool = True,
    ) -> None:
        self._attempts = attempts
        self._username = username
        self._hash = password_hash
        self._secret = secret
        self._clock = clock
        self._secure = secure_cookie
        self._signer = URLSafeTimedSerializer(secret, salt=_SALT) if secret else None

    # -- sign in --------------------------------------------------------------------------------

    def login(self, username: str, password: str, ip: str) -> str:
        """The cookie value for a correct sign-in, or ApiError 401, 429, 503. Blocking (argon2, database)."""
        if self._signer is None or not self._hash:
            logger.error("admin_login_not_configured")
            raise ApiError(
                ErrorCode.SERVICE_UNAVAILABLE, DEFAULT_MESSAGES[ErrorCode.SERVICE_UNAVAILABLE], 503
            )
        now = self._clock()
        ip_hash = self._ip_hash(ip, now)
        blocked = self._blocked_until(ip_hash, now)
        if blocked is not None:
            raise ApiError(
                ErrorCode.RATE_LIMITED,
                "Too many failed sign-in attempts. Please try again later.",
                429,
                retry_after=max(1, int((blocked - now).total_seconds() + 0.999)),
                headers={"Retry-After": str(max(1, int((blocked - now).total_seconds() + 0.999)))},
            )
        ok = self._check(username, password)
        self._record(ip_hash, ok)
        if not ok:
            raise ApiError(ErrorCode.UNAUTHORIZED, "The user name or password is not correct.", 401)
        return self._signer.dumps({"u": self._username, "n": secrets.token_hex(8)})

    def _check(self, username: str, password: str) -> bool:
        name_ok = hmac.compare_digest(username.encode(), self._username.encode())
        try:
            _hasher.verify(self._hash, password)  # always runs, so a wrong name costs the same time
            password_ok = True
        except (VerificationError, InvalidHashError):
            password_ok = False
        return name_ok and password_ok

    def _blocked_until(self, ip_hash: str, now: datetime.datetime) -> datetime.datetime | None:
        try:
            failures = self._attempts.failures_since(ip_hash, now - BLOCK_DURATION)  # newest first
        except RetrievalError:
            logger.warning("login_attempts_unavailable")  # fail open: the password is still required
            return None
        if len(failures) >= MAX_FAILURES and failures[0] - failures[MAX_FAILURES - 1] <= FAILURE_WINDOW:
            until = failures[0] + BLOCK_DURATION
            return until if until > now else None
        return None

    def _record(self, ip_hash: str, success: bool) -> None:
        try:
            self._attempts.record(ip_hash, success)
        except RetrievalError:
            logger.warning("login_attempt_not_recorded")

    def _ip_hash(self, ip: str, now: datetime.datetime) -> str:
        """SHA-256 of the address with the day and the secret: it cannot be looked up and changes daily."""
        return hashlib.sha256(f"{self._secret}|{now.date().isoformat()}|{ip}".encode()).hexdigest()

    # -- the cookie -----------------------------------------------------------------------------

    def set_cookie(self, response: Response, token: str) -> None:
        response.set_cookie(
            COOKIE_NAME,
            token,
            max_age=SESSION_SECONDS,
            httponly=True,
            secure=self._secure,
            samesite="lax",
            path="/",
        )

    @staticmethod
    def clear_cookie(response: Response) -> None:
        response.delete_cookie(COOKIE_NAME, path="/")

    def verify(self, request: Request) -> AdminUser | None:
        """The signed-in admin of this request, or ``None`` (no cookie, bad signature, older than 8 hours)."""
        token = request.cookies.get(COOKIE_NAME)
        if token is None or self._signer is None:
            return None
        try:
            payload = self._signer.loads(token, max_age=SESSION_SECONDS)
        except BadSignature:  # includes SignatureExpired
            return None
        if not isinstance(payload, dict) or payload.get("u") != self._username:  # pyright: ignore[reportUnknownMemberType]
            return None
        return AdminUser(self._username)


def unauthorized() -> ApiError:
    return ApiError(ErrorCode.UNAUTHORIZED, DEFAULT_MESSAGES[ErrorCode.UNAUTHORIZED], 401)
