import json
from collections.abc import Iterator

import httpx
import pytest
from aletheia_model import (
    LLMInvalidOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
    OllamaChat,
)
from pydantic import BaseModel

MESSAGES = [Message(role="user", content="Say OK")]


def ndjson(*objs: dict[str, object]) -> bytes:
    return b"".join(json.dumps(o).encode() + b"\n" for o in objs)


STREAM_BODY = ndjson(
    {"message": {"role": "assistant", "content": "O"}, "done": False},
    {"message": {"role": "assistant", "content": "K"}, "done": False},
    {"message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 12, "eval_count": 2},
)


def make(transport: httpx.MockTransport) -> OllamaChat:
    return OllamaChat(
        base_url="http://ollama.test", model="qwen2.5:7b-instruct", client=httpx.Client(transport=transport)
    )


def test_SRS_6_4_ollama_stream_parses_ndjson() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=STREAM_BODY)

    chunks = list(make(httpx.MockTransport(handler)).stream(MESSAGES, max_tokens=64, temperature=0.2))

    assert [c.text for c in chunks] == ["O", "K", ""]
    assert [c.done for c in chunks] == [False, False, True]
    assert chunks[-1].usage is not None
    assert (chunks[-1].usage.input_tokens, chunks[-1].usage.output_tokens) == (12, 2)
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/chat"
    assert body["stream"] is True
    assert body["model"] == "qwen2.5:7b-instruct"
    assert body["options"] == {"num_predict": 64, "temperature": 0.2}
    assert body["messages"] == [{"role": "user", "content": "Say OK"}]


def test_SRS_6_4_ollama_stream_skips_blank_lines() -> None:
    body = b"\n" + STREAM_BODY + b"\n"
    chat = make(httpx.MockTransport(lambda r: httpx.Response(200, content=body)))
    assert [c.text for c in chat.stream(MESSAGES, 8, 0.0)] == ["O", "K", ""]


class _TrackedStream(httpx.SyncByteStream):
    def __init__(self, lines: list[bytes]) -> None:
        self.lines = lines
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        yield from self.lines

    def close(self) -> None:
        self.closed = True


def test_NFR_AVL_02_ollama_closing_stream_closes_http_response() -> None:
    tracked = _TrackedStream(STREAM_BODY.splitlines(keepends=True))
    chat = make(httpx.MockTransport(lambda r: httpx.Response(200, stream=tracked)))

    gen = chat.stream(MESSAGES, 8, 0.0)
    assert next(gen).text == "O"
    assert tracked.closed is False
    gen.close()
    assert tracked.closed is True


@pytest.mark.parametrize(
    ("status", "retryable"), [(429, True), (500, True), (503, True), (400, False), (404, False)]
)
def test_NFR_AVL_02_ollama_http_status_mapping(status: int, retryable: bool) -> None:
    chat = make(httpx.MockTransport(lambda r: httpx.Response(status, text="nope")))
    with pytest.raises(LLMUnavailableError) as stream_err:
        list(chat.stream(MESSAGES, 8, 0.0))
    with pytest.raises(LLMUnavailableError) as complete_err:
        chat.complete(MESSAGES)
    for err in (stream_err.value, complete_err.value):
        assert err.status_code == status
        assert err.retryable is retryable


def test_NFR_AVL_02_ollama_timeout_maps_to_llm_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    chat = make(httpx.MockTransport(handler))
    with pytest.raises(LLMTimeoutError):
        list(chat.stream(MESSAGES, 8, 0.0))
    with pytest.raises(LLMTimeoutError):
        chat.complete(MESSAGES)


def test_NFR_AVL_02_ollama_connect_error_is_unavailable_not_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    chat = make(httpx.MockTransport(handler))
    with pytest.raises(LLMUnavailableError) as stream_err:
        list(chat.stream(MESSAGES, 8, 0.0))
    with pytest.raises(LLMUnavailableError) as complete_err:
        chat.complete(MESSAGES)
    assert stream_err.value.retryable is False
    assert complete_err.value.retryable is False
    assert stream_err.value.status_code is None


@pytest.mark.parametrize(
    "make_exc",
    [
        lambda r: httpx.DecodingError("bad gzip", request=r),
        lambda r: httpx.TooManyRedirects("loop", request=r),
        lambda r: httpx.HTTPError("generic"),
        lambda r: httpx.StreamConsumed(),
    ],
    ids=["decoding", "redirects", "http_error", "stream_error"],
)
def test_SRS_6_4_ollama_decoding_error_maps_to_unavailable(make_exc) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise make_exc(request)

    chat = make(httpx.MockTransport(handler))
    with pytest.raises(LLMUnavailableError) as stream_err:
        list(chat.stream(MESSAGES, 8, 0.0))
    with pytest.raises(LLMUnavailableError) as complete_err:
        chat.complete(MESSAGES)
    assert stream_err.value.retryable is False
    assert complete_err.value.retryable is False


def test_SRS_6_4_ollama_negative_token_counts_map_to_unavailable() -> None:
    body = ndjson({"message": {"content": ""}, "done": True, "prompt_eval_count": -1, "eval_count": 2})
    with pytest.raises(LLMUnavailableError, match="token counts"):
        list(make(httpx.MockTransport(lambda r: httpx.Response(200, content=body))).stream(MESSAGES, 8, 0))
    neg = {"message": {"content": "x"}, "prompt_eval_count": 3, "eval_count": -5}
    with pytest.raises(LLMUnavailableError, match="token counts"):
        make(httpx.MockTransport(lambda r: httpx.Response(200, json=neg))).complete(MESSAGES)


def test_SRS_6_4_ollama_stream_error_line_and_truncated_stream() -> None:
    err_body = ndjson({"error": "model crashed"})
    with pytest.raises(LLMUnavailableError, match="model crashed"):
        list(
            make(httpx.MockTransport(lambda r: httpx.Response(200, content=err_body))).stream(MESSAGES, 8, 0)
        )

    bad = b"{not json}\n"
    with pytest.raises(LLMUnavailableError, match="malformed"):
        list(make(httpx.MockTransport(lambda r: httpx.Response(200, content=bad))).stream(MESSAGES, 8, 0))

    truncated = ndjson({"message": {"content": "O"}, "done": False})
    with pytest.raises(LLMUnavailableError, match="before the final"):
        list(
            make(httpx.MockTransport(lambda r: httpx.Response(200, content=truncated))).stream(MESSAGES, 8, 0)
        )


class Answer(BaseModel):
    verdict: str
    score: int


def test_SRS_6_4_ollama_complete_plain() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, json={"message": {"content": "OK"}, "done": True, "prompt_eval_count": 5, "eval_count": 1}
        )

    completion = make(httpx.MockTransport(handler)).complete(MESSAGES)

    assert completion.text == "OK"
    assert completion.parsed is None
    assert completion.model_id == "qwen2.5:7b-instruct"
    assert (completion.usage.input_tokens, completion.usage.output_tokens) == (5, 1)
    body = json.loads(seen[0].content)
    assert body["stream"] is False
    assert "format" not in body
    assert body["options"] == {"temperature": 0.0}


def test_SRS_6_4_ollama_complete_with_schema_passes_format_and_parses() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        content = json.dumps({"verdict": "good", "score": 3})
        return httpx.Response(
            200, json={"message": {"content": content}, "prompt_eval_count": 7, "eval_count": 4}
        )

    completion = make(httpx.MockTransport(handler)).complete(MESSAGES, schema=Answer)

    assert json.loads(seen[0].content)["format"] == Answer.model_json_schema()
    assert isinstance(completion.parsed, Answer)
    assert completion.parsed.score == 3


def test_SRS_6_4_ollama_complete_invalid_schema_output() -> None:
    chat = make(httpx.MockTransport(lambda r: httpx.Response(200, json={"message": {"content": "not json"}})))
    with pytest.raises(LLMInvalidOutputError):
        chat.complete(MESSAGES, schema=Answer)


def test_SRS_6_4_ollama_complete_non_json_and_error_body() -> None:
    with pytest.raises(LLMUnavailableError, match="not JSON"):
        make(httpx.MockTransport(lambda r: httpx.Response(200, content=b"<html>"))).complete(MESSAGES)
    with pytest.raises(LLMUnavailableError, match="boom"):
        make(httpx.MockTransport(lambda r: httpx.Response(200, json={"error": "boom"}))).complete(MESSAGES)


def test_NFR_AVL_02_ollama_is_reachable_and_has_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200, json={"models": [{"name": "qwen2.5:7b-instruct"}, {"name": "bge-m3:latest"}]}
        )

    chat = make(httpx.MockTransport(handler))
    assert chat.is_reachable() is True
    assert chat.has_model() is True
    assert chat.has_model("bge-m3") is True  # ":latest" is implied
    assert chat.has_model("llama3") is False


def test_NFR_AVL_02_ollama_unreachable_server() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    down = make(httpx.MockTransport(refuse))
    assert down.is_reachable() is False
    assert down.has_model() is False
    assert make(httpx.MockTransport(lambda r: httpx.Response(500))).is_reachable() is False
    assert make(httpx.MockTransport(lambda r: httpx.Response(200, content=b"nope"))).is_reachable() is False
    assert make(httpx.MockTransport(lambda r: httpx.Response(200, json={}))).has_model() is False


def test_NFR_PORT_02_ollama_defaults_come_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://example.test:1234/")
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "other-model")
    chat = OllamaChat()
    assert chat.base_url == "http://example.test:1234"
    assert chat.model_id == "other-model"
    chat.close()

    monkeypatch.delenv("OLLAMA_BASE_URL")
    monkeypatch.delenv("OLLAMA_CHAT_MODEL")
    default = OllamaChat()
    assert default.base_url == "http://localhost:11434"
    assert default.model_id == "qwen2.5:7b-instruct"
    default.close()
