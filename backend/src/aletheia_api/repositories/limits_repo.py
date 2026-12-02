"""Counters behind the rate limits and the daily spend cap (NFR-AVL-04, NFR-SEC-08).

Tables ``rate_limit_buckets`` and ``llm_costs_daily``. Both are written with one atomic upsert, so two
requests at the same moment cannot lose a count. Synchronous: call with ``asyncio.to_thread``.
"""

from __future__ import annotations

import datetime
from decimal import Decimal

from psycopg import sql

from aletheia_api.repositories.chunk_repo import ConnectionFactory, translate_db_errors

_HIT = sql.SQL(
    """INSERT INTO rate_limit_buckets (key, window_start, count) VALUES (%(key)s, %(start)s, 1)
       ON CONFLICT (key, window_start) DO UPDATE SET count = rate_limit_buckets.count + 1
       RETURNING count"""
)
_COST_TODAY = sql.SQL("SELECT cost_eur FROM llm_costs_daily WHERE day = %(day)s")
_COST_RECENT = sql.SQL(
    "SELECT day, cost_eur, calls FROM llm_costs_daily WHERE day > %(since)s ORDER BY day DESC"
)
_COST_ADD = sql.SQL(
    """INSERT INTO llm_costs_daily (day, cost_eur, calls) VALUES (%(day)s, %(cost)s, %(calls)s)
       ON CONFLICT (day) DO UPDATE SET cost_eur = llm_costs_daily.cost_eur + EXCLUDED.cost_eur,
                                      calls = llm_costs_daily.calls + EXCLUDED.calls"""
)

_FAILURES = sql.SQL(
    """SELECT attempted_at FROM login_attempts
       WHERE ip_hash = %(ip_hash)s AND NOT success AND attempted_at >= %(since)s
       ORDER BY attempted_at DESC LIMIT 20"""
)
_ATTEMPT = sql.SQL("INSERT INTO login_attempts (ip_hash, success) VALUES (%(ip_hash)s, %(success)s)")


class RateLimitRepository:
    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def hit(self, key: str, window_start: datetime.datetime) -> int:
        """Count one request in the window and return the new count (the first request returns 1)."""
        with translate_db_errors("rate_limit_hit"), self._connect() as conn:
            row = conn.execute(_HIT, {"key": key, "start": window_start}).fetchone()
        return int(row[0]) if row else 1


class CostRepository:
    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def cost_on(self, day: datetime.date) -> Decimal:
        with translate_db_errors("cost_on"), self._connect() as conn:
            row = conn.execute(_COST_TODAY, {"day": day}).fetchone()
        return Decimal(row[0]) if row else Decimal(0)

    def recent(self, days: int) -> list[tuple[datetime.date, Decimal, int]]:
        """Daily totals of the last ``days`` days, newest first (the dashboard on /admin)."""
        since = datetime.datetime.now(datetime.UTC).date() - datetime.timedelta(days=days)
        with translate_db_errors("cost_recent"), self._connect() as conn:
            rows = conn.execute(_COST_RECENT, {"since": since}).fetchall()
        return [(r[0], Decimal(r[1]), int(r[2])) for r in rows]

    def add(self, day: datetime.date, cost: Decimal, calls: int = 1) -> None:
        with translate_db_errors("cost_add"), self._connect() as conn:
            conn.execute(_COST_ADD, {"day": day, "cost": cost, "calls": calls})


class LoginAttemptRepository:
    """Admin sign-in attempts per hashed IP (``login_attempts``, deleted after a day)."""

    def __init__(self, connect: ConnectionFactory) -> None:
        self._connect = connect

    def failures_since(self, ip_hash: str, since: datetime.datetime) -> list[datetime.datetime]:
        """Failed attempts since ``since``, newest first."""
        with translate_db_errors("login_failures"), self._connect() as conn:
            rows = conn.execute(_FAILURES, {"ip_hash": ip_hash, "since": since}).fetchall()
        return [row[0] for row in rows]

    def record(self, ip_hash: str, success: bool) -> None:
        with translate_db_errors("login_record"), self._connect() as conn:
            conn.execute(_ATTEMPT, {"ip_hash": ip_hash, "success": success})
