"""Start, watch and cancel ingestion runs from the admin page (FR-ADM-02, UC-09).

The job is Data's ``aletheia_data.ingestion`` command, started as its own process so a long run never
blocks the API and survives a request. The API only starts it, reads its progress from ``ingestion_runs``
and sets ``cancel_requested_at``; the job writes everything else (D-33).
"""

from __future__ import annotations

import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from typing import Protocol

from aletheia_data.ingestion.report import RunReport
from aletheia_data.ingestion.scope import LoadScope

from aletheia_api.repositories.ingestion_repo import CancelResult, IngestionRepository

START_WAIT_S = 20.0  # how long to wait for the new run to show up in the table
POLL_S = 0.25
EXIT_RUN_IN_PROGRESS = 2  # exit code of the job when another run is active
API_ALL = "all_light_vehicles"  # the contract's name for the "all light vehicles" scope
JOB_ALL = "all_light"  # Data's name for it


class RunInProgressError(Exception):
    """Another run is active (one at a time, FR-ADM-02)."""


class IngestionStartError(Exception):
    """The job could not be started or stopped before it created its run."""


class JobHandle(Protocol):
    def returncode(self) -> int | None:
        """The exit code, or ``None`` while the process still runs."""


class JobLauncher(Protocol):
    def start(self, scope: LoadScope) -> JobHandle: ...


class _Process:
    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self._process = process

    def returncode(self) -> int | None:
        return self._process.poll()


class SubprocessLauncher:
    """Runs ``python -m aletheia_data.ingestion.cli`` with the API's environment (the ingest role)."""

    def start(self, scope: LoadScope) -> JobHandle:
        command = [sys.executable, "-m", "aletheia_data.ingestion.cli"]
        if scope.makes != JOB_ALL:
            command += ["--makes", *scope.makes]
        command += ["--year-from", str(scope.year_from), "--year-to", str(scope.year_to)]
        try:
            process = subprocess.Popen(  # noqa: S603 (fixed module, arguments validated by LoadScope)
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
            )
        except OSError as exc:
            raise IngestionStartError("the ingestion job could not be started") from exc
        return _Process(process)


def to_api_scope(scope: dict[str, object]) -> dict[str, object]:
    """The stored scope with the contract's name for "all light vehicles"."""
    return {**scope, "makes": API_ALL} if scope.get("makes") == JOB_ALL else dict(scope)


def to_load_scope(makes: list[str] | str | None, year_from: int | None, year_to: int | None) -> LoadScope:
    """A validated scope; ``makes`` of ``None``, ``all_light_vehicles`` or ``all_light`` means all."""
    values: dict[str, object] = {}
    if isinstance(makes, list):
        values["makes"] = makes
    elif makes in (None, API_ALL, JOB_ALL):
        values["makes"] = JOB_ALL
    else:
        raise ValueError('makes must be "all_light_vehicles" or a list of make names')
    if year_from is not None:
        values["year_from"] = year_from
    if year_to is not None:
        values["year_to"] = year_to
    return LoadScope.model_validate(values)


class IngestionService:
    def __init__(
        self,
        repo: IngestionRepository,
        launcher: JobLauncher | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        wait_s: float = START_WAIT_S,
    ) -> None:
        self._repo = repo
        self._launcher = launcher or SubprocessLauncher()
        self._sleep = sleep
        self._clock = clock
        self._wait_s = wait_s

    def list_runs(self) -> list[RunReport]:
        return self._repo.list()

    def get_run(self, run_id: uuid.UUID) -> RunReport | None:
        return self._repo.get(run_id)

    def start(self, scope: LoadScope) -> RunReport:
        """Start the job and return its run once it exists. Raises ``RunInProgressError``."""
        if self._repo.running_id() is not None:
            raise RunInProgressError
        job = self._launcher.start(scope)
        deadline = self._clock() + self._wait_s
        while True:
            running = self._repo.running_id()
            if running is not None:
                report = self._repo.get(running)
                if report is not None:
                    return report
            code = job.returncode()
            if code is not None:
                # The job ended before we saw its run. It may even have finished a fast run (no change).
                latest = self._repo.list(1)
                if code == 0 and latest:
                    return latest[0]
                if code == EXIT_RUN_IN_PROGRESS:
                    raise RunInProgressError
                raise IngestionStartError("the ingestion job stopped before it started a run")
            if self._clock() >= deadline:
                raise IngestionStartError("the ingestion job did not report a run in time")
            self._sleep(POLL_S)

    def cancel(self, run_id: uuid.UUID) -> CancelResult:
        return self._repo.request_cancel(run_id)
