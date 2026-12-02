"""Langfuse tracer (FR-OBS-01, NFR-AVL-02): spans and scores sent to Langfuse Cloud (EU) over HTTP.

* Implements ``Tracer``. Every span of the ``LLMClient`` (``llm.stream``, ``llm.embed``, ...) becomes an
  observation of the current trace; ``trace_id`` comes from a callable, so the API decides what a trace is
  (one per request). Spans that carry a ``model`` become *generations* with token usage and cost.
* **It never breaks an answer.** Events go into a buffer; a background thread sends them in batches. When
  Langfuse is unreachable the buffer keeps up to 1,000 events and retries later; beyond that the oldest are
  dropped with one warning per drop burst (NFR-AVL-02).
* Only the public ingestion API is used (no SDK dependency). The keys go in the ``Authorization`` header
  only and are never logged.
"""

from __future__ import annotations

import base64
import collections
import datetime
import logging
import threading
import uuid
from collections.abc import Callable
from types import TracebackType
from typing import Any

import httpx

from aletheia_model.interfaces import Span

logger = logging.getLogger(__name__)

MAX_BUFFER = 1000
BATCH_SIZE = 50
FLUSH_INTERVAL_S = 2.0
SEND_TIMEOUT_S = 5.0
INGESTION_PATH = "/api/public/ingestion"


def _iso(moment: datetime.datetime) -> str:
    return moment.astimezone(datetime.UTC).isoformat().replace("+00:00", "Z")


def _plain(value: object) -> Any:
    """JSON-safe form of a span attribute (Decimals and other objects become text or numbers)."""
    if isinstance(value, bool | int | float | str) or value is None:
        return value
    if hasattr(value, "__float__"):
        try:
            return float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            pass
    return str(value)


class LangfuseSpan:
    """One timed step. Used as a context manager; it is queued when the block ends."""

    def __init__(self, tracer: LangfuseTracer, name: str, trace_id: str) -> None:
        self._tracer = tracer
        self._name = name
        self._trace_id = trace_id
        self._attributes: dict[str, object] = {}
        self._start = tracer.now()

    def set_attribute(self, key: str, value: object) -> None:
        self._attributes[key] = value

    def __enter__(self) -> Span:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        if exc_type is not None and "status" not in self._attributes:
            self._attributes["status"] = (
                "cancelled" if exc_type.__name__ in {"GeneratorExit", "CancelledError"} else "error"
            )
            self._attributes.setdefault("error", exc_type.__name__)
        self._tracer.finish(self._name, self._trace_id, self._start, self._attributes)
        return None


class LangfuseTracer:
    def __init__(
        self,
        public_key: str,
        secret_key: str,
        host: str,
        trace_id: Callable[[], str],
        client: httpx.Client | None = None,
        max_buffer: int = MAX_BUFFER,
        flush_interval: float = FLUSH_INTERVAL_S,
        clock: Callable[[], datetime.datetime] | None = None,
        start_thread: bool = True,
    ) -> None:
        token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        self._headers = {"Authorization": f"Basic {token}", "Content-Type": "application/json"}
        self._url = host.rstrip("/") + INGESTION_PATH
        self._trace_id = trace_id
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client()
        self._buffer: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_buffer)
        self._max = max_buffer
        self._dropped = 0
        self._lock = threading.Lock()
        self._known_traces: collections.OrderedDict[str, None] = collections.OrderedDict()
        self._clock = clock or (lambda: datetime.datetime.now(datetime.UTC))
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._interval = flush_interval
        self._thread: threading.Thread | None = None
        self._start_thread = start_thread

    # -- Tracer ---------------------------------------------------------------------------------

    def now(self) -> datetime.datetime:
        return self._clock()

    def span(self, name: str) -> LangfuseSpan:
        return LangfuseSpan(self, name, self._trace_id() or "no-trace")

    def score(self, trace_id: str, name: str, value: float) -> None:
        self._ensure_trace(trace_id)
        self._queue(
            "score-create",
            {
                "id": uuid.uuid4().hex,
                "traceId": trace_id,
                "name": name,
                "value": float(value),
                "dataType": "NUMERIC",
            },
        )

    # -- events ---------------------------------------------------------------------------------

    def finish(
        self, name: str, trace_id: str, start: datetime.datetime, attributes: dict[str, object]
    ) -> None:
        self._ensure_trace(trace_id)
        attrs = {k: _plain(v) for k, v in attributes.items()}
        body: dict[str, Any] = {
            "id": uuid.uuid4().hex,
            "traceId": trace_id,
            "name": name,
            "startTime": _iso(start),
            "endTime": _iso(self.now()),
            "metadata": attrs,
            "level": "ERROR" if attrs.get("status") == "error" else "DEFAULT",
        }
        model = attrs.get("model")
        if isinstance(model, str) and ("input_tokens" in attrs or "output_tokens" in attrs):
            body["model"] = model
            body["usage"] = {
                "input": attrs.get("input_tokens") or 0,
                "output": attrs.get("output_tokens") or 0,
                "unit": "TOKENS",
            }
            cost = attrs.get("cost_eur")
            if isinstance(cost, int | float):
                body["costDetails"] = {"total": cost}
            self._queue("generation-create", body)
        else:
            self._queue("span-create", body)

    def _ensure_trace(self, trace_id: str) -> None:
        with self._lock:
            if trace_id in self._known_traces:
                return
            self._known_traces[trace_id] = None
            while len(self._known_traces) > 2000:
                self._known_traces.popitem(last=False)
        self._queue(
            "trace-create",
            {"id": trace_id, "name": "chat", "timestamp": _iso(self.now())},
        )

    def _queue(self, kind: str, body: dict[str, Any]) -> None:
        event = {"id": uuid.uuid4().hex, "type": kind, "timestamp": _iso(self.now()), "body": body}
        with self._lock:
            if len(self._buffer) >= self._max:
                self._dropped += 1
                if self._dropped == 1:
                    logger.warning("langfuse_buffer_full_oldest_dropped", extra={"limit": self._max})
            self._buffer.append(event)  # a full deque drops its oldest entry
        if self._start_thread:
            self._ensure_thread()
        self._wake.set()

    # -- sending --------------------------------------------------------------------------------

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._buffer)

    def flush(self) -> bool:
        """Send everything buffered. ``False`` when Langfuse is unreachable (the events stay buffered)."""
        while True:
            with self._lock:
                batch = [self._buffer.popleft() for _ in range(min(BATCH_SIZE, len(self._buffer)))]
            if not batch:
                with self._lock:
                    self._dropped = 0
                return True
            if not self._send(batch):
                with self._lock:
                    # back to the front in order; if the buffer filled up meanwhile the newest entries win
                    for event in reversed(batch):
                        if len(self._buffer) < self._max:
                            self._buffer.appendleft(event)
                return False

    def _send(self, batch: list[dict[str, Any]]) -> bool:
        try:
            response = self._client.post(
                self._url, json={"batch": batch}, headers=self._headers, timeout=SEND_TIMEOUT_S
            )
        except httpx.HTTPError as exc:
            logger.warning("langfuse_unreachable", extra={"error": type(exc).__name__})
            return False
        if response.status_code in (200, 201, 207):
            return True
        if response.status_code in (400, 401, 403, 404, 422):
            # a rejected batch will never be accepted: drop it instead of retrying forever
            logger.warning("langfuse_rejected_batch", extra={"status": response.status_code})
            return True
        logger.warning("langfuse_error", extra={"status": response.status_code})
        return False

    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, name="langfuse-flush", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self._interval)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                if not self.flush():
                    self._stop.wait(self._interval * 5)  # back off while Langfuse is down
            except Exception as exc:
                logger.warning("langfuse_flush_failed", extra={"error": type(exc).__name__})

    def close(self) -> None:
        """Try one last flush, stop the thread and close the client."""
        self._stop.set()
        self._wake.set()
        try:
            self.flush()
        finally:
            if self._owns_client:
                self._client.close()
