"""Rate limits and the daily spend cap (NFR-AVL-04, NFR-SEC-08, NFR-PRIV-01)."""

from __future__ import annotations

import datetime
from decimal import Decimal

import pytest
from aletheia_api.platform.rate_limit import (
    IP_PER_DAY,
    SESSION_PER_MINUTE,
    RateLimiter,
    SpendGuard,
    client_ip,
)
from aletheia_api.retrieval.models import RetrievalError
from fastapi import Request

UTC = datetime.UTC
SESSION = "s" * 40


class MemoryCounters:
    def __init__(self) -> None:
        self.counts: dict[tuple[str, datetime.datetime], int] = {}
        self.fail = False

    def hit(self, key: str, window_start: datetime.datetime) -> int:
        if self.fail:
            raise RetrievalError("down")
        self.counts[(key, window_start)] = self.counts.get((key, window_start), 0) + 1
        return self.counts[(key, window_start)]


class Clock:
    def __init__(self, now: datetime.datetime) -> None:
        self.now = now

    def __call__(self) -> datetime.datetime:
        return self.now


START = datetime.datetime(2026, 12, 2, 10, 30, 15, tzinfo=UTC)


def limiter(counters: MemoryCounters, clock: Clock, **kwargs: int) -> RateLimiter:
    return RateLimiter(counters, secret="pepper", clock=clock, **kwargs)


# --- NFR-AVL-04 -------------------------------------------------------------------------------


def test_NFR_AVL_04_the_defaults_are_20_a_minute_per_session_and_200_a_day_per_ip() -> None:
    assert (SESSION_PER_MINUTE, IP_PER_DAY) == (20, 200)


def test_NFR_AVL_04_twenty_questions_a_minute_pass_and_the_21st_is_limited() -> None:
    lim = limiter(MemoryCounters(), Clock(START))
    assert all(lim.check(SESSION, "1.2.3.4") is None for _ in range(20))
    over = lim.check(SESSION, "1.2.3.4")
    assert over is not None and over.which == "session"


def test_NFR_AVL_04_retry_after_is_the_seconds_until_the_minute_ends() -> None:
    clock = Clock(START)  # 10:30:15
    lim = limiter(MemoryCounters(), clock, session_per_minute=1)
    lim.check(SESSION, "1.2.3.4")
    over = lim.check(SESSION, "1.2.3.4")
    assert over is not None and over.retry_after == 45


def test_NFR_AVL_04_the_next_minute_starts_a_new_window() -> None:
    clock = Clock(START)
    lim = limiter(MemoryCounters(), clock, session_per_minute=1)
    lim.check(SESSION, "1.2.3.4")
    assert lim.check(SESSION, "1.2.3.4") is not None
    clock.now = START + datetime.timedelta(seconds=46)  # 10:31:01
    assert lim.check(SESSION, "1.2.3.4") is None


def test_NFR_AVL_04_sessions_are_counted_separately() -> None:
    lim = limiter(MemoryCounters(), Clock(START), session_per_minute=1)
    assert lim.check("a" * 40, "1.2.3.4") is None
    assert lim.check("b" * 40, "1.2.3.5") is None
    assert lim.check("a" * 40, "1.2.3.4") is not None


def test_NFR_AVL_04_two_hundred_a_day_per_ip_across_sessions() -> None:
    lim = limiter(MemoryCounters(), Clock(START), ip_per_day=3)
    for i in range(3):
        assert lim.check(f"{i}" * 40, "9.9.9.9") is None  # a fresh session each time
    over = lim.check("x" * 40, "9.9.9.9")
    assert over is not None and over.which == "ip"
    assert lim.check("x" * 40, "8.8.8.8") is None  # another address is fine


def test_NFR_AVL_04_ip_retry_after_runs_until_midnight_utc() -> None:
    lim = limiter(MemoryCounters(), Clock(START), ip_per_day=1)
    lim.check(SESSION, "9.9.9.9")
    over = lim.check("y" * 40, "9.9.9.9")
    assert over is not None
    assert over.retry_after == 13 * 3600 + 29 * 60 + 45  # 10:30:15 to 24:00:00


def test_NFR_AVL_04_the_ip_window_resets_the_next_day() -> None:
    clock = Clock(START)
    lim = limiter(MemoryCounters(), clock, ip_per_day=1)
    lim.check(SESSION, "9.9.9.9")
    assert lim.check("y" * 40, "9.9.9.9") is not None
    clock.now = START + datetime.timedelta(days=1)
    assert lim.check("y" * 40, "9.9.9.9") is None


def test_NFR_AVL_04_a_database_problem_lets_the_request_through() -> None:
    counters = MemoryCounters()
    counters.fail = True
    assert limiter(counters, Clock(START)).check(SESSION, "1.2.3.4") is None


# --- NFR-PRIV-01: no raw identifiers in the counter keys ----------------------------------------


def test_NFR_PRIV_01_keys_hold_neither_the_session_id_nor_the_ip_address() -> None:
    counters = MemoryCounters()
    limiter(counters, Clock(START)).check(SESSION, "203.0.113.77")
    keys = [key for key, _ in counters.counts]
    assert len(keys) == 2
    assert not any(SESSION in key or "203.0.113.77" in key for key in keys)
    assert keys[0].startswith("session:") and keys[0].endswith(":min")
    assert keys[1].startswith("ip:") and keys[1].endswith(":day")


def test_NFR_PRIV_01_the_ip_hash_changes_every_day() -> None:
    counters = MemoryCounters()
    clock = Clock(START)
    lim = limiter(counters, clock)
    lim.check(SESSION, "203.0.113.77")
    clock.now = START + datetime.timedelta(days=1)
    lim.check(SESSION, "203.0.113.77")
    ip_keys = [key for key, _ in counters.counts if key.startswith("ip:")]
    assert len(set(ip_keys)) == 2


def test_NFR_PRIV_01_the_secret_is_part_of_the_hash() -> None:
    first, second = MemoryCounters(), MemoryCounters()
    RateLimiter(first, secret="one", clock=Clock(START)).check(SESSION, "1.2.3.4")
    RateLimiter(second, secret="two", clock=Clock(START)).check(SESSION, "1.2.3.4")
    assert {k for k, _ in first.counts}.isdisjoint({k for k, _ in second.counts})


# --- client address ---------------------------------------------------------------------------


def request(client: tuple[str, int] | None, forwarded: str | None = None) -> Request:
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return Request({"type": "http", "headers": headers, "client": client})


def test_NFR_AVL_04_client_address_is_the_socket_peer_by_default() -> None:
    assert (
        client_ip(request(("203.0.113.5", 1234), forwarded="6.6.6.6"), trust_forwarded_for=False)
        == "203.0.113.5"
    )


def test_NFR_AVL_04_a_proxy_header_is_used_only_when_trusted() -> None:
    req = request(("10.0.0.2", 1), forwarded="198.51.100.9, 10.0.0.2")
    assert client_ip(req, trust_forwarded_for=True) == "198.51.100.9"


@pytest.mark.parametrize("forwarded", ["not-an-ip", "", "1.2.3"])
def test_NFR_AVL_04_a_broken_header_does_not_crash_or_let_clients_pick_a_key(forwarded: str) -> None:
    result = client_ip(request(("10.0.0.2", 1), forwarded=forwarded), trust_forwarded_for=True)
    assert result in {"10.0.0.2", "unknown"}


def test_NFR_AVL_04_no_client_means_unknown() -> None:
    assert client_ip(request(None), trust_forwarded_for=False) == "unknown"


# --- NFR-SEC-08: spend cap ----------------------------------------------------------------------


class MemoryCosts:
    def __init__(self) -> None:
        self.days: dict[datetime.date, Decimal] = {}
        self.calls: dict[datetime.date, int] = {}
        self.fail = False

    def cost_on(self, day: datetime.date) -> Decimal:
        if self.fail:
            raise RetrievalError("down")
        return self.days.get(day, Decimal(0))

    def add(self, day: datetime.date, cost: Decimal, calls: int = 1) -> None:
        if self.fail:
            raise RetrievalError("down")
        self.days[day] = self.days.get(day, Decimal(0)) + cost
        self.calls[day] = self.calls.get(day, 0) + calls


def test_NFR_SEC_08_answering_stops_when_the_day_reaches_the_cap() -> None:
    costs = MemoryCosts()
    guard = SpendGuard(costs, Decimal("0.10"), clock=Clock(START))
    assert guard.exhausted() is False
    guard.record(Decimal("0.06"))
    assert guard.exhausted() is False
    guard.record(Decimal("0.04"))
    assert guard.exhausted() is True  # reached, not only exceeded


def test_NFR_SEC_08_the_cap_applies_per_day() -> None:
    costs, clock = MemoryCosts(), Clock(START)
    guard = SpendGuard(costs, Decimal("0.01"), clock=clock)
    guard.record(Decimal("0.02"))
    assert guard.exhausted() is True
    clock.now = START + datetime.timedelta(days=1)
    assert guard.exhausted() is False


def test_NFR_SEC_08_every_question_counts_as_a_call_even_at_zero_cost() -> None:
    costs = MemoryCosts()
    guard = SpendGuard(costs, Decimal("1"), clock=Clock(START))
    guard.record(Decimal(0))
    guard.record(Decimal(0))
    assert costs.calls[START.date()] == 2


def test_NFR_SEC_08_a_negative_cost_never_lowers_the_total() -> None:
    costs = MemoryCosts()
    guard = SpendGuard(costs, Decimal("1"), clock=Clock(START))
    guard.record(Decimal("0.5"))
    guard.record(Decimal("-9"))
    assert costs.days[START.date()] == Decimal("0.5")


@pytest.mark.parametrize("cap", [Decimal(0), Decimal("-1")])
def test_NFR_SEC_08_a_cap_of_zero_or_less_stops_answering(cap: Decimal) -> None:
    assert SpendGuard(MemoryCosts(), cap, clock=Clock(START)).exhausted() is True


def test_NFR_SEC_08_a_database_problem_does_not_stop_answers_or_raise() -> None:
    costs = MemoryCosts()
    costs.fail = True
    guard = SpendGuard(costs, Decimal("1"), clock=Clock(START))
    assert guard.exhausted() is False
    guard.record(Decimal("0.5"))  # logged, not raised
