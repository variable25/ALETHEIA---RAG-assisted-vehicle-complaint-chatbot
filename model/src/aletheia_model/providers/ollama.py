"""Ollama chat adapter (development provider, qwen2.5:7b-instruct). Implements ``ChatProvider``."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import cast

import httpx
from pydantic import BaseModel, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from aletheia_model.errors import LLMInvalidOutputError, LLMTimeoutError, LLMUnavailableError
from aletheia_model.types import Chunk, Completion, Message, Usage

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT_S = 5.0
_PROBE_TIMEOUT_S = 2.0


class OllamaSettings(BaseSettings):
    """Defaults read from ``OLLAMA_BASE_URL`` and ``OLLAMA_CHAT_MODEL``."""

    model_config = SettingsConfigDict(extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "qwen2.5:7b-instruct"


def _as_dict(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _as_int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _content(data: dict[str, object]) -> str:
    return str(_as_dict(data.get("message")).get("content") or "")


class OllamaChat:
    """Talks to a local Ollama server over its ``/api/chat`` endpoint.

    The client is synchronous (the ``LLMClient`` runs it in a worker thread). Closing the iterator
    returned by :meth:`stream` closes the HTTP response, which cancels generation upstream.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
        complete_temperature: float = 0.0,
    ) -> None:
        settings = OllamaSettings()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model_id: str = model or settings.ollama_chat_model
        self._timeout = httpx.Timeout(timeout, connect=min(timeout, _CONNECT_TIMEOUT_S))
        self._complete_temperature = complete_temperature
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    # -- ChatProvider ---------------------------------------------------------------------------

    def stream(self, messages: list[Message], max_tokens: int, temperature: float) -> Iterator[Chunk]:
        payload = self._payload(
            messages, stream=True, options={"num_predict": max_tokens, "temperature": temperature}
        )
        done_seen = False
        try:
            with self._client.stream(
                "POST", f"{self.base_url}/api/chat", json=payload, timeout=self._timeout
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise self._status_error(response)
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    data = self._parse_line(line)
                    if "error" in data:
                        raise LLMUnavailableError(f"Ollama error: {data['error']}")
                    text = _content(data)
                    if data.get("done") is True:
                        done_seen = True
                        yield Chunk(text=text, usage=self._usage(data), done=True)
                        break
                    if text:
                        yield Chunk(text=text)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Ollama request timed out: {exc!r}") from exc
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise LLMUnavailableError(f"Ollama connection failed: {exc!r}") from exc
        if not done_seen:
            raise LLMUnavailableError("Ollama stream ended before the final message")

    def complete(self, messages: list[Message], schema: type[BaseModel] | None = None) -> Completion:
        payload = self._payload(messages, stream=False, options={"temperature": self._complete_temperature})
        if schema is not None:
            payload["format"] = schema.model_json_schema()
        try:
            response = self._client.post(f"{self.base_url}/api/chat", json=payload, timeout=self._timeout)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Ollama request timed out: {exc!r}") from exc
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise LLMUnavailableError(f"Ollama connection failed: {exc!r}") from exc
        if response.status_code >= 400:
            raise self._status_error(response)
        try:
            data = _as_dict(cast(object, response.json()))
        except ValueError as exc:
            raise LLMUnavailableError("Ollama returned a body that is not JSON") from exc
        if "error" in data:
            raise LLMUnavailableError(f"Ollama error: {data['error']}")
        text = _content(data)
        parsed: BaseModel | None = None
        if schema is not None:
            try:
                parsed = schema.model_validate_json(text)
            except ValidationError as exc:
                raise LLMInvalidOutputError(f"reply does not match {schema.__name__}: {exc}") from exc
        return Completion(text=text, usage=self._usage(data), model_id=self.model_id, parsed=parsed)

    # -- helpers --------------------------------------------------------------------------------

    def is_reachable(self) -> bool:
        """True when the server answers ``GET /api/tags`` within 2 s (used by ``/ready``)."""
        return self._installed_models() is not None

    def has_model(self, model: str | None = None) -> bool:
        """True when the server is reachable and has ``model`` (default: this adapter's model) pulled."""
        wanted = model or self.model_id
        installed = self._installed_models()
        if installed is None:
            return False
        candidates = {wanted, wanted if ":" in wanted else f"{wanted}:latest"}
        return any(name in candidates for name in installed)

    def _installed_models(self) -> list[str] | None:
        try:
            response = self._client.get(f"{self.base_url}/api/tags", timeout=_PROBE_TIMEOUT_S)
            if response.status_code != 200:
                return None
            body = _as_dict(cast(object, response.json()))
        except (httpx.HTTPError, ValueError):
            return None
        models = body.get("models")
        if not isinstance(models, list):
            return []
        entries = [_as_dict(item) for item in cast(list[object], models)]
        return [str(entry["name"]) for entry in entries if "name" in entry]

    def _payload(
        self, messages: list[Message], *, stream: bool, options: dict[str, object]
    ) -> dict[str, object]:
        return {
            "model": self.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
            "options": options,
        }

    @staticmethod
    def _parse_line(line: str) -> dict[str, object]:
        try:
            return _as_dict(cast(object, json.loads(line)))
        except ValueError as exc:
            raise LLMUnavailableError("Ollama sent a malformed stream line") from exc

    @staticmethod
    def _usage(data: dict[str, object]) -> Usage:
        try:
            return Usage(
                input_tokens=_as_int(data.get("prompt_eval_count")),
                output_tokens=_as_int(data.get("eval_count")),
            )
        except ValidationError as exc:  # e.g. negative token counts
            raise LLMUnavailableError(f"Ollama sent invalid token counts: {exc}") from exc

    @staticmethod
    def _status_error(response: httpx.Response) -> LLMUnavailableError:
        status = response.status_code
        retryable = status == 429 or status >= 500
        logger.warning("Ollama returned HTTP %s", status)
        return LLMUnavailableError(f"Ollama returned HTTP {status}", status_code=status, retryable=retryable)
