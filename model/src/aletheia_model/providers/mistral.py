"""Mistral chat adapter (EU API, used when deployed). Implements ``ChatProvider`` (NFR-PORT-02, D-10).

Talks to Mistral's OpenAI-style ``/v1/chat/completions``. The key comes from ``MISTRAL_API_KEY`` and is only
ever sent in the ``Authorization`` header: it is never logged and never part of an error message. Like
``OllamaChat`` the client is synchronous (``LLMClient`` runs it in a worker thread) and closing the iterator
of :meth:`stream` closes the HTTP response, which cancels generation upstream.

Paid calls are not made by the tests: they use a mocked ``httpx`` transport.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import cast

import httpx
from pydantic import BaseModel, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from aletheia_model.errors import (
    LLMInvalidOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
    ProviderNotConfiguredError,
)
from aletheia_model.types import Chunk, Completion, Message, Usage

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.mistral.ai"
DEFAULT_MODEL = "mistral-small-latest"
_CONNECT_TIMEOUT_S = 5.0


class MistralSettings(BaseSettings):
    """Read from ``MISTRAL_API_KEY``, ``MISTRAL_CHAT_MODEL`` and ``MISTRAL_BASE_URL``."""

    model_config = SettingsConfigDict(extra="ignore")

    mistral_api_key: SecretStr = SecretStr("")
    mistral_chat_model: str = DEFAULT_MODEL
    mistral_base_url: str = DEFAULT_BASE_URL


def _as_dict(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _as_list(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def _as_int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


class MistralChat:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
        complete_temperature: float = 0.0,
    ) -> None:
        settings = MistralSettings()
        self._api_key = api_key if api_key is not None else settings.mistral_api_key.get_secret_value()
        if not self._api_key:
            raise ProviderNotConfiguredError("MISTRAL_API_KEY is not set")
        self.base_url = (base_url or settings.mistral_base_url).rstrip("/")
        self.model_id: str = model or settings.mistral_chat_model
        self._timeout = httpx.Timeout(timeout, connect=min(timeout, _CONNECT_TIMEOUT_S))
        self._complete_temperature = complete_temperature
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __repr__(self) -> str:  # never show the key
        return f"MistralChat(model={self.model_id!r}, base_url={self.base_url!r})"

    # -- ChatProvider ---------------------------------------------------------------------------

    def stream(self, messages: list[Message], max_tokens: int, temperature: float) -> Iterator[Chunk]:
        payload = self._payload(messages, stream=True, max_tokens=max_tokens, temperature=temperature)
        usage: Usage | None = None
        done_seen = False
        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=self._timeout,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise self._status_error(response)
                for line in response.iter_lines():
                    data = self._data_line(line)
                    if data is None:
                        continue
                    if data == "[DONE]":
                        done_seen = True
                        break
                    event = self._parse(data)
                    usage = self._usage(event) or usage
                    text = self._delta(event)
                    if text:
                        yield Chunk(text=text)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Mistral request timed out: {type(exc).__name__}") from exc
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise LLMUnavailableError(f"Mistral connection failed: {type(exc).__name__}") from exc
        if not done_seen:
            raise LLMUnavailableError("Mistral stream ended before [DONE]")
        yield Chunk(text="", usage=usage or Usage(input_tokens=0, output_tokens=0), done=True)

    def complete(self, messages: list[Message], schema: type[BaseModel] | None = None) -> Completion:
        payload = self._payload(
            messages, stream=False, max_tokens=None, temperature=self._complete_temperature
        )
        if schema is not None:
            payload["response_format"] = {"type": "json_object"}
        try:
            response = self._client.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Mistral request timed out: {type(exc).__name__}") from exc
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise LLMUnavailableError(f"Mistral connection failed: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise self._status_error(response)
        try:
            data = _as_dict(cast(object, response.json()))
        except ValueError as exc:
            raise LLMUnavailableError("Mistral returned a body that is not JSON") from exc
        choices = _as_list(data.get("choices"))
        message = _as_dict(_as_dict(choices[0]).get("message")) if choices else {}
        text = str(message.get("content") or "")
        parsed: BaseModel | None = None
        if schema is not None:
            try:
                parsed = schema.model_validate_json(text)
            except ValidationError as exc:
                raise LLMInvalidOutputError(f"reply does not match {schema.__name__}") from exc
        return Completion(
            text=text,
            usage=self._usage(data) or Usage(input_tokens=0, output_tokens=0),
            model_id=self.model_id,
            parsed=parsed,
        )

    # -- helpers --------------------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"}

    def _payload(
        self, messages: list[Message], *, stream: bool, max_tokens: int | None, temperature: float
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return payload

    @staticmethod
    def _data_line(line: str) -> str | None:
        """The payload of a server-sent ``data:`` line, or ``None`` for blank lines and comments."""
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return None
        return stripped[5:].strip() or None

    @staticmethod
    def _parse(data: str) -> dict[str, object]:
        try:
            return _as_dict(cast(object, json.loads(data)))
        except ValueError as exc:
            raise LLMUnavailableError("Mistral sent a malformed stream line") from exc

    @staticmethod
    def _delta(event: dict[str, object]) -> str:
        choices = _as_list(event.get("choices"))
        if not choices:
            return ""
        return str(_as_dict(_as_dict(choices[0]).get("delta")).get("content") or "")

    @staticmethod
    def _usage(data: dict[str, object]) -> Usage | None:
        raw = _as_dict(data.get("usage"))
        if not raw:
            return None
        try:
            return Usage(
                input_tokens=_as_int(raw.get("prompt_tokens")),
                output_tokens=_as_int(raw.get("completion_tokens")),
            )
        except ValidationError as exc:
            raise LLMUnavailableError("Mistral sent invalid token counts") from exc

    @staticmethod
    def _status_error(response: httpx.Response) -> LLMUnavailableError:
        status = response.status_code
        retryable = status == 429 or status >= 500
        logger.warning("Mistral returned HTTP %s", status)  # the body is not logged: it can echo the prompt
        return LLMUnavailableError(f"Mistral returned HTTP {status}", status_code=status, retryable=retryable)
