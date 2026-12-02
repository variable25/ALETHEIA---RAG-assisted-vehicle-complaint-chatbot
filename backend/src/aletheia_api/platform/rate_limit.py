"""Rate limits and the daily spend cap (NFR-AVL-04, NFR-SEC-08, NFR-PRIV-01).

* **20 questions per minute per session** and **200 questions per day per IP address.** Over a limit the
  chat answers ``429`` with the seconds until the window ends in ``retry_after`` and a ``Retry-After``
  header.
* **No raw identifiers in the database.** The bucket key holds a SHA-256 of the session ID, and of the IP
  address together with the day and a secret, so a table dump gives neither a usable cookie nor an address.
* The counters are one atomic upsert each. If the counter store is down the request is let through (and
  logged): the chat needs the same database anyway, and a limiter must never be the reason an answer fails.
* **Spend cap:** the cost of every answer is added to the day's total; when the total reaches the cap the
  chat stops answering questions (small talk is free and still works).
"""

from __future__ import annotations

import datetime
import hashlib
import ipaddress
import logging
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from fastapi import Request

from aletheia_api.retrieval.models import RetrievalError

logger = logging.getLogger(__name__)

SESSION_PER_MINUTE = 20
IP_PER_DAY = 200


class Counters(Protocol):
    def hit(self, key: str, window_start: datetime.datetime) -> int: ...


class Costs(Protocol):
    def cost_on(self, day: datetime.date) -> Decimal: ...

    def add(self, day: datetime.date, cost: Decimal, calls: int = ...) -> None: ...


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


def _digest(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Limited:
    """A limit was exceeded: ``retry_after`` is the number of seconds until the window ends."""

    which: str  # "session" | "ip"
    retry_after: int


class RateLimiter:
    def __init__(
        self,
        counters: Counters,
        secret: str = "",
        session_per_minute: int = SESSION_PER_MINUTE,
        ip_per_day: int = IP_PER_DAY,
        clock: Callable[[], datetime.datetime] = _utc_now,
    ) -> None:
        self._counters = counters
        self._secret = secret
        self._session_limit = session_per_minute
        self._ip_limit = ip_per_day
        self._clock = clock

    def check(self, session_id: str, ip: str) -> Limited | None:
        """Count this question and say whether a limit is exceeded. Synchronous (database)."""
        now = self._clock()
        minute = now.replace(second=0, microsecond=0)
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            if (
                self._counters.hit(f"session:{_digest(self._secret, session_id)[:32]}:min", minute)
                > self._session_limit
            ):
                return Limited("session", _seconds_until(minute + datetime.timedelta(minutes=1), now))
            # The IP is hashed with the day and the secret: it cannot be looked up and changes daily.
            if (
                self._counters.hit(f"ip:{_digest(self._secret, day.isoformat(), ip)[:32]}:day", day)
                > self._ip_limit
            ):
                return Limited("ip", _seconds_until(day + datetime.timedelta(days=1), now))
        except RetrievalError:
            logger.warning("rate_limit_unavailable")  # fail open
        return None


def _seconds_until(end: datetime.datetime, now: datetime.datetime) -> int:
    return max(1, int((end - now).total_seconds() + 0.999))


def client_ip(request: Request, trust_forwarded_for: bool) -> str:
    """The client's address. Behind a proxy that sets ``X-Forwarded-For`` (a setting), its first entry."""
    candidate = request.client.host if request.client else ""
    if trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if forwarded:
            candidate = forwarded
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return "unknown"


class SpendGuard:
    """The daily spend cap. ``cap_eur`` of 0 or less means nothing may be spent (answering is off)."""

    def __init__(
        self,
        costs: Costs,
        cap_eur: Decimal,
        clock: Callable[[], datetime.datetime] = _utc_now,
    ) -> None:
        self._costs = costs
        self._cap = cap_eur
        self._clock = clock

    @property
    def cap_eur(self) -> Decimal:
        return self._cap

    def exhausted(self) -> bool:
        """True when today's recorded cost has reached the cap. A database problem does not stop answers."""
        if self._cap <= 0:
            return True
        try:
            return self._costs.cost_on(self._clock().date()) >= self._cap
        except RetrievalError:
            logger.warning("spend_cap_unavailable")
            return False

    def record(self, cost_eur: Decimal) -> None:
        """Add the cost of one question (also 0, so the day's call count is right)."""
        try:
            self._costs.add(self._clock().date(), max(cost_eur, Decimal(0)), 1)
        except RetrievalError:
            logger.warning("spend_record_failed")
