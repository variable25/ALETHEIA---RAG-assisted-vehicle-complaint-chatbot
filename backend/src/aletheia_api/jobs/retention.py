"""The scheduled retention job (NFR-PRIV-02): runs once a day and logs how many rows each rule removed.

Inside the API it is a background loop started with the app (``RETENTION_ENABLED``). It can also run once
from the command line, for example from a cron job or a platform scheduler::

    python -m aletheia_api.jobs.retention
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Protocol

from aletheia_api.retrieval.models import RetrievalError

logger = logging.getLogger(__name__)

DAY_SECONDS = 24 * 3600
FIRST_RUN_DELAY_SECONDS = 300  # let the app settle after a start
RETRY_SECONDS = 3600  # after a failed run (database down), try again in an hour


class Retention(Protocol):
    def run(self) -> dict[str, int]: ...


async def run_once(retention: Retention) -> dict[str, int] | None:
    """One pass. Logs the counts; a database problem is logged and returns ``None``."""
    try:
        counts = await asyncio.to_thread(retention.run)
    except RetrievalError:
        logger.warning("retention_failed")
        return None
    logger.info("retention_done", extra={"removed": counts, "total": sum(counts.values())})
    return counts


async def run_forever(
    get_retention: Callable[[], Retention],
    first_delay: float = FIRST_RUN_DELAY_SECONDS,
    interval: float = DAY_SECONDS,
    retry: float = RETRY_SECONDS,
) -> None:
    """Run daily until cancelled. ``get_retention`` is called per run, so the app starts without a database."""
    await asyncio.sleep(first_delay)
    while True:
        try:
            counts = await run_once(get_retention())
        except Exception as exc:  # the loop must survive anything
            logger.warning("retention_error", extra={"error": type(exc).__name__})
            counts = None
        await asyncio.sleep(interval if counts is not None else retry)


def main() -> int:
    """Run the job once from the command line. Exit code 0 on success, 1 when the database was unreachable."""
    from aletheia_api.platform.logging import configure_logging
    from aletheia_api.platform.settings import get_settings
    from aletheia_api.repositories.db import create_pool
    from aletheia_api.repositories.retention_repo import RetentionRepository

    settings = get_settings()
    configure_logging(settings.log_level, settings.service_name)
    pool = create_pool(settings)
    pool.open(wait=False)
    try:
        counts = asyncio.run(run_once(RetentionRepository(pool.connection)))
    finally:
        pool.close()
    return 0 if counts is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
