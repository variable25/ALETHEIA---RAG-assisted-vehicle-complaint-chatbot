"""Connection pool for the API role ``aletheia_api`` (NFR-SEC-03).

Plain (sync) psycopg in worker threads, like the readiness check: psycopg's async mode cannot run
on the ProactorEventLoop that asyncio uses by default on Windows. Repositories are sync and the
services call them through ``asyncio.to_thread``.
"""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg_pool import ConnectionPool

from aletheia_api.platform.settings import Settings

DEFAULT_STATEMENT_TIMEOUT_MS = 5000


def create_pool(
    settings: Settings,
    *,
    min_size: int = 1,
    max_size: int = 4,
    statement_timeout_ms: int = DEFAULT_STATEMENT_TIMEOUT_MS,
    connect_timeout_s: int = 2,
    acquire_timeout_s: float = 2.0,
) -> ConnectionPool[psycopg.Connection[tuple[Any, ...]]]:
    """A small pool, **not yet open**: the caller runs ``pool.open()`` at startup and ``close()`` at shutdown.

    Connections use autocommit (every repository call that needs a transaction opens one explicitly)
    and a server-side ``statement_timeout`` so a stuck query cannot hold a worker thread forever.
    """
    conninfo = settings.database_dsn(
        connect_timeout=connect_timeout_s,
        options=f"-c statement_timeout={int(statement_timeout_ms)}",
    )
    return ConnectionPool(
        conninfo,
        min_size=min_size,
        max_size=max_size,
        kwargs={"autocommit": True},
        timeout=acquire_timeout_s,
        open=False,
        name="aletheia-api",
    )
