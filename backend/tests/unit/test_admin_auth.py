"""Admin sign-in, lockout and the admin cookie (FR-ADM-01)."""

from __future__ import annotations

import datetime
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from aletheia_api.api.deps import require_admin
from aletheia_api.app import create_app
from aletheia_api.platform.admin_auth import (
    BLOCK_DURATION,
    COOKIE_NAME,
    MAX_FAILURES,
    SESSION_SECONDS,
    AdminAuth,
    AdminUser,
)
from aletheia_api.platform.errors import ApiError
from aletheia_api.platform.settings import Settings
from aletheia_api.retrieval.models import RetrievalError
from argon2 import PasswordHasher
from fastapi import Depends, FastAPI
from itsdangerous import URLSafeTimedSerializer

UTC = datetime.UTC
PASSWORD = "correct horse battery staple"
HASH = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1).hash(PASSWORD)  # cheap parameters for tests
SECRET = "unit-test-secret-" + "x" * 20
START = datetime.datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime.datetime = START) -> None:
        self.now = now

    def __call__(self) -> datetime.datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += datetime.timedelta(**kwargs)


class MemoryAttempts:
    def __init__(self) -> None:
        self.rows: list[tuple[str, datetime.datetime, bool]] = []
        self.fail = False
        self.clock: Clock | None = None

    def failures_since(self, ip_hash: str, since: datetime.datetime) -> list[datetime.datetime]:
        if self.fail:
            raise RetrievalError("down")
        found = [t for h, t, ok in self.rows if h == ip_hash and not ok and t >= since]
        return sorted(found, reverse=True)

    def record(self, ip_hash: str, success: bool) -> None:
        if self.fail:
            raise RetrievalError("down")
        assert self.clock is not None
        self.rows.append((ip_hash, self.clock.now, success))


def make_auth(**kwargs: Any) -> tuple[AdminAuth, MemoryAttempts, Clock]:
    clock = kwargs.pop("clock", None) or Clock()
    attempts = MemoryAttempts()
    attempts.clock = clock
    params: dict[str, Any] = {"username": "admin", "password_hash": HASH, "secret": SECRET}
    params.update(kwargs)
    return AdminAuth(attempts, clock=clock, **params), attempts, clock


def fail_login(auth: AdminAuth, ip: str = "1.2.3.4") -> ApiError:
    with pytest.raises(ApiError) as caught:
        auth.login("admin", "wrong password", ip)
    return caught.value


# --- sign-in ----------------------------------------------------------------------------------


def test_FR_ADM_01_correct_credentials_give_a_signed_token() -> None:
    auth, attempts, _ = make_auth()
    token = auth.login("admin", PASSWORD, "1.2.3.4")
    assert URLSafeTimedSerializer(SECRET, salt="aletheia-admin-session").loads(token)["u"] == "admin"
    assert [ok for _, _, ok in attempts.rows] == [True]


@pytest.mark.parametrize(
    ("username", "password"), [("admin", "nope"), ("root", PASSWORD), ("root", "nope"), ("", "")]
)
def test_FR_ADM_01_any_wrong_part_is_the_same_401(username: str, password: str) -> None:
    auth, _, _ = make_auth()
    with pytest.raises(ApiError) as caught:
        auth.login(username, password, "1.2.3.4")
    assert caught.value.status_code == 401
    assert caught.value.message == "The user name or password is not correct."


def test_FR_ADM_01_the_password_is_checked_even_when_the_user_name_is_wrong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    import aletheia_api.platform.admin_auth as module

    class Spy:
        def __init__(self, real: PasswordHasher) -> None:
            self.real = real

        def verify(self, hash_: str, password: str) -> bool:
            calls.append(password)
            return self.real.verify(hash_, password)

    monkeypatch.setattr(module, "_hasher", Spy(module._hasher))  # pyright: ignore[reportPrivateUsage]
    auth, _, _ = make_auth()
    fail_login_with(auth, "root", PASSWORD)
    assert calls == [PASSWORD]  # same work, so the timing does not show which part was wrong


def fail_login_with(auth: AdminAuth, username: str, password: str) -> None:
    with pytest.raises(ApiError):
        auth.login(username, password, "1.2.3.4")


@pytest.mark.parametrize(
    "kwargs", [{"password_hash": ""}, {"secret": ""}, {"password_hash": "not-an-argon-hash"}]
)
def test_FR_ADM_01_without_a_usable_configuration_nobody_can_sign_in(kwargs: dict[str, str]) -> None:
    auth, _, _ = make_auth(**kwargs)
    with pytest.raises(ApiError) as caught:
        auth.login("admin", PASSWORD, "1.2.3.4")
    assert caught.value.status_code in {401, 503}
    assert caught.value.status_code != 204


# --- lockout (AC 2) ---------------------------------------------------------------------------


def test_FR_ADM_01_five_failures_in_ten_minutes_block_the_ip_for_fifteen() -> None:
    auth, _, clock = make_auth()
    for _ in range(MAX_FAILURES):
        assert fail_login(auth).status_code == 401
        clock.advance(seconds=30)
    blocked = fail_login(auth)  # even the right password would be refused now
    assert blocked.status_code == 429
    assert blocked.retry_after is not None and 0 < blocked.retry_after <= BLOCK_DURATION.total_seconds()
    assert blocked.headers == {"Retry-After": str(blocked.retry_after)}
    with pytest.raises(ApiError) as caught:
        auth.login("admin", PASSWORD, "1.2.3.4")
    assert caught.value.status_code == 429


def test_FR_ADM_01_the_block_ends_fifteen_minutes_after_the_last_failure() -> None:
    auth, _, clock = make_auth()
    for _ in range(MAX_FAILURES):
        fail_login(auth)
    clock.advance(minutes=14, seconds=50)
    assert fail_login(auth).status_code == 429
    clock.advance(seconds=20)  # 15 minutes and 10 seconds after the 5th failure
    assert auth.login("admin", PASSWORD, "1.2.3.4")


def test_FR_ADM_01_blocked_attempts_do_not_extend_the_block() -> None:
    auth, attempts, clock = make_auth()
    for _ in range(MAX_FAILURES):
        fail_login(auth)
    for _ in range(10):
        clock.advance(seconds=60)
        fail_login(auth)  # 429s: not counted
    assert len(attempts.rows) == MAX_FAILURES
    clock.advance(minutes=6)  # 16 minutes after the last real failure
    assert auth.login("admin", PASSWORD, "1.2.3.4")


def test_FR_ADM_01_failures_spread_over_more_than_ten_minutes_do_not_block() -> None:
    auth, _, clock = make_auth()
    for _ in range(MAX_FAILURES):
        fail_login(auth)
        clock.advance(minutes=3)  # 12 minutes between the first and the fifth
    assert fail_login(auth).status_code == 401  # a sixth failure, still not blocked
    assert auth.login("admin", PASSWORD, "1.2.3.4")


def test_FR_ADM_01_four_failures_are_not_enough() -> None:
    auth, _, _ = make_auth()
    for _ in range(MAX_FAILURES - 1):
        fail_login(auth)
    assert auth.login("admin", PASSWORD, "1.2.3.4")


def test_FR_ADM_01_the_lockout_is_per_ip() -> None:
    auth, _, _ = make_auth()
    for _ in range(MAX_FAILURES):
        fail_login(auth, "1.2.3.4")
    assert fail_login(auth, "1.2.3.4").status_code == 429
    assert auth.login("admin", PASSWORD, "5.6.7.8")


def test_NFR_PRIV_01_the_ip_is_stored_only_as_a_daily_salted_hash() -> None:
    auth, attempts, clock = make_auth()
    fail_login(auth, "203.0.113.9")
    clock.advance(days=1)
    fail_login(auth, "203.0.113.9")
    hashes = [h for h, _, _ in attempts.rows]
    assert all(len(h) == 64 and "203.0.113.9" not in h for h in hashes)
    assert hashes[0] != hashes[1]  # not linkable across days


def test_FR_ADM_01_a_database_problem_does_not_open_the_door_or_lock_everyone_out() -> None:
    auth, attempts, _ = make_auth()
    attempts.fail = True
    assert fail_login(auth).status_code == 401  # the password is still required
    assert auth.login("admin", PASSWORD, "1.2.3.4")  # and a correct one still works


# --- cookie -----------------------------------------------------------------------------------


def request_with(auth: AdminAuth, token: str | None) -> Any:
    from fastapi import Request

    headers = [(b"cookie", f"{COOKIE_NAME}={token}".encode())] if token is not None else []
    return Request({"type": "http", "headers": headers})


def test_FR_ADM_01_a_valid_cookie_identifies_the_admin() -> None:
    auth, _, _ = make_auth()
    token = auth.login("admin", PASSWORD, "1.2.3.4")
    assert auth.verify(request_with(auth, token)) == AdminUser("admin")


def test_FR_ADM_01_sessions_expire_after_eight_hours() -> None:
    clock = Clock()
    auth, _, _ = make_auth(clock=clock)
    token = auth.login("admin", PASSWORD, "1.2.3.4")
    assert SESSION_SECONDS == 8 * 3600
    other = URLSafeTimedSerializer(SECRET, salt="aletheia-admin-session")
    old = other.dumps({"u": "admin", "n": "x"})
    assert auth.verify(request_with(auth, token)) is not None
    # a token older than the lifetime: check by signing in the past through a manipulated timestamp
    import time

    real_time = time.time
    try:
        time.time = lambda: real_time() + SESSION_SECONDS + 5  # type: ignore[assignment]
        assert auth.verify(request_with(auth, old)) is None
    finally:
        time.time = real_time  # type: ignore[assignment]


@pytest.mark.parametrize("token", [None, "", "garbage", "a.b.c"])
def test_FR_ADM_01_missing_or_garbled_cookies_are_not_admin(token: str | None) -> None:
    auth, _, _ = make_auth()
    assert auth.verify(request_with(auth, token)) is None


def test_FR_ADM_01_a_token_signed_with_another_secret_or_purpose_is_refused() -> None:
    auth, _, _ = make_auth()
    foreign = URLSafeTimedSerializer("another-secret-" + "y" * 20, salt="aletheia-admin-session").dumps(
        {"u": "admin"}
    )
    other_purpose = URLSafeTimedSerializer(SECRET, salt="something-else").dumps({"u": "admin"})
    wrong_user = URLSafeTimedSerializer(SECRET, salt="aletheia-admin-session").dumps({"u": "root"})
    for token in (foreign, other_purpose, wrong_user):
        assert auth.verify(request_with(auth, token)) is None


# --- HTTP -------------------------------------------------------------------------------------


@pytest.fixture
def make_client() -> Callable[..., tuple[httpx.AsyncClient, FastAPI, Clock]]:
    def factory(**kwargs: Any) -> tuple[httpx.AsyncClient, FastAPI, Clock]:
        auth, _, clock = make_auth(**kwargs)
        app = create_app(Settings(_env_file=None), readiness_checks={}, services={"admin_auth": auth})  # type: ignore[call-arg]

        @app.get("/v1/admin/_probe")
        async def probe(user: AdminUser = Depends(require_admin)) -> dict[str, str]:
            return {"user": user.username}

        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
        )
        return client, app, clock

    return factory


async def test_FR_ADM_01_login_sets_an_http_only_cookie_and_the_probe_route_then_works(
    make_client: Callable[..., tuple[httpx.AsyncClient, FastAPI, Clock]],
) -> None:
    client, _, _ = make_client()
    async with client:
        response = await client.post("/v1/admin/login", json={"username": "admin", "password": PASSWORD})
        assert response.status_code == 204 and response.content == b""
        header = response.headers["set-cookie"].lower()
        assert header.startswith(f"{COOKIE_NAME}=") and "httponly" in header and "samesite=lax" in header
        assert "max-age=28800" in header and "secure" in header
        probe = await client.get(
            "/v1/admin/_probe", headers={"cookie": f"{COOKIE_NAME}={response.cookies.get(COOKIE_NAME) or ''}"}
        )
    assert probe.status_code == 200 and probe.json() == {"user": "admin"}


async def test_FR_ADM_01_ac1_admin_api_without_a_session_is_401(
    make_client: Callable[..., tuple[httpx.AsyncClient, FastAPI, Clock]],
) -> None:
    client, _, _ = make_client()
    async with client:
        responses = [
            await client.get("/v1/admin/_probe"),
            await client.get("/v1/admin/_probe", headers={"cookie": f"{COOKIE_NAME}={'garbage'}"}),
            await client.post("/v1/admin/logout"),
        ]
    assert {r.status_code for r in responses} == {401}
    assert {r.json()["error"]["code"] for r in responses} == {"unauthorized"}


async def test_FR_ADM_01_wrong_password_is_401_and_the_sixth_attempt_in_a_row_is_429_with_retry_after(
    make_client: Callable[..., tuple[httpx.AsyncClient, FastAPI, Clock]],
) -> None:
    client, _, _ = make_client()
    async with client:
        codes = [
            (await client.post("/v1/admin/login", json={"username": "admin", "password": "bad"})).status_code
            for _ in range(5)
        ]
        sixth = await client.post("/v1/admin/login", json={"username": "admin", "password": PASSWORD})
    assert codes == [401] * 5
    assert sixth.status_code == 429
    assert sixth.json()["error"]["code"] == "rate_limited"
    assert int(sixth.headers["retry-after"]) == sixth.json()["error"]["retry_after"] > 0
    assert "set-cookie" not in sixth.headers


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"username": "admin"},
        {"password": "x"},
        {"username": "", "password": "x"},
        {"username": "a", "password": "x", "z": 1},
    ],
)
async def test_NFR_SEC_04_invalid_login_bodies_are_400(
    make_client: Callable[..., tuple[httpx.AsyncClient, FastAPI, Clock]], body: dict[str, Any]
) -> None:
    client, _, _ = make_client()
    async with client:
        response = await client.post("/v1/admin/login", json=body)
    assert response.status_code == 400


async def test_FR_ADM_01_the_password_never_appears_in_error_bodies(
    make_client: Callable[..., tuple[httpx.AsyncClient, FastAPI, Clock]],
) -> None:
    client, _, _ = make_client()
    async with client:
        response = await client.post(
            "/v1/admin/login", json={"username": "admin", "password": "my-secret-guess"}
        )
        invalid = await client.post("/v1/admin/login", json={"username": "", "password": "my-secret-guess"})
    assert "my-secret-guess" not in response.text and "my-secret-guess" not in invalid.text


async def test_FR_ADM_01_logout_clears_the_cookie(
    make_client: Callable[..., tuple[httpx.AsyncClient, FastAPI, Clock]],
) -> None:
    client, _, _ = make_client()
    async with client:
        login = await client.post("/v1/admin/login", json={"username": "admin", "password": PASSWORD})
        token = login.cookies.get(COOKIE_NAME) or ""
        out = await client.post("/v1/admin/logout", headers={"cookie": f"{COOKIE_NAME}={token}"})
    assert out.status_code == 204
    assert (
        f'{COOKIE_NAME}=""' in out.headers["set-cookie"] or "max-age=0" in out.headers["set-cookie"].lower()
    )


async def test_FR_ADM_01_an_unconfigured_server_answers_503_to_login(
    make_client: Callable[..., tuple[httpx.AsyncClient, FastAPI, Clock]],
) -> None:
    client, _, _ = make_client(password_hash="")
    async with client:
        response = await client.post("/v1/admin/login", json={"username": "admin", "password": PASSWORD})
    assert response.status_code == 503
