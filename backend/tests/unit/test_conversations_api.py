"""``/v1/conversations`` endpoints and the service behind them (FR-UI-07, NFR-PRIV-01)."""

from __future__ import annotations

import datetime
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from aletheia_api.app import create_app
from aletheia_api.platform.session import COOKIE_NAME
from aletheia_api.platform.settings import Settings
from aletheia_api.repositories.conversation_repo import ConversationDetail, ConversationRow, MessageRow
from aletheia_api.repositories.record_repo import RecordInfo
from aletheia_api.retrieval.models import ScoredChunk
from aletheia_api.services.conversations import ConversationsService

SESSION = "s" * 40
OTHER = "o" * 40
CONV = uuid.uuid4()
CHUNK = uuid.uuid4()
NOW = datetime.datetime(2026, 12, 2, 10, 0, tzinfo=datetime.UTC)


def message(role: str, text: str, **kwargs: Any) -> MessageRow:
    base: dict[str, Any] = {
        "id": uuid.uuid4(),
        "role": role,
        "text": text,
        "answer_type": "answer" if role == "assistant" else None,
        "language": "en",
        "rewritten_question": None,
        "filters": {},
        "citations": [],
        "flags": [],
        "trace_id": "t-1",
        "created_at": NOW,
        "rating": None,
    }
    return MessageRow(**{**base, **kwargs})


class FakeData:
    """In-memory conversations of one session."""

    def __init__(self) -> None:
        self.rows = [ConversationRow(CONV, "Brake recalls", NOW)]
        self.messages = [
            message("user", "Brake recalls for the F-150?", filters={"make": "FORD"}),
            message(
                "assistant",
                "Recall 23V456000 covers brake hoses [1].",
                citations=[
                    {"n": 1, "record_id": "recall:23V456000", "chunk_id": str(CHUNK), "offsets": [0, 40]},
                    {"n": 2, "record_id": "recall:GONE", "chunk_id": str(uuid.uuid4()), "offsets": [0, 5]},
                    {"broken": "entry"},
                ],
                rating="up",
            ),
        ]
        self.renamed: list[tuple[uuid.UUID, str, str]] = []
        self.deleted: list[tuple[uuid.UUID, str]] = []
        self.limit_seen: int | None = None

    def list_conversations(self, session_id: str, limit: int = 30) -> list[ConversationRow]:
        self.limit_seen = limit
        return self.rows if session_id == SESSION else []

    def get_conversation(self, conversation_id: uuid.UUID, session_id: str) -> ConversationDetail | None:
        if session_id != SESSION or conversation_id != CONV:
            return None
        return ConversationDetail(self.rows[0], self.messages)

    def rename(self, conversation_id: uuid.UUID, session_id: str, title: str) -> bool:
        if session_id != SESSION or conversation_id != CONV:
            return False
        self.renamed.append((conversation_id, session_id, title))
        return True

    def delete(self, conversation_id: uuid.UUID, session_id: str) -> bool:
        if session_id != SESSION or conversation_id != CONV:
            return False
        self.deleted.append((conversation_id, session_id))
        return True


class FakeRecords:
    def get_infos(self, record_ids: list[str]) -> dict[str, RecordInfo]:
        info = RecordInfo(
            record_id="recall:23V456000",
            type="recall",
            source_id="23V456000",
            title="Brake hose",
            vehicle_summary="Ford F-150 · 2022",
            date=datetime.date(2023, 5, 1),
            components=["Brakes"],
        )
        return {r: info for r in record_ids if r == info.record_id}


class FakeChunks:
    def get_chunks(self, chunk_ids: list[uuid.UUID]) -> dict[uuid.UUID, ScoredChunk]:
        text = "The brake hose may crack and leak fluid. " * 10
        return {
            c: ScoredChunk(chunk_id=c, record_id="recall:23V456000", score=0, source="fused", text=text)
            for c in chunk_ids
            if c == CHUNK
        }


@pytest.fixture
def data() -> FakeData:
    return FakeData()


@pytest.fixture
def make_client(data: FakeData) -> Callable[[], httpx.AsyncClient]:
    def factory() -> httpx.AsyncClient:
        service = ConversationsService(data, FakeRecords(), FakeChunks())
        app = create_app(
            Settings(_env_file=None),  # type: ignore[call-arg]
            readiness_checks={},
            services={"conversations": service},
        )
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
        )

    return factory


def cookie(value: str = SESSION) -> dict[str, str]:
    return {"cookie": f"{COOKIE_NAME}={value}"}


# --- list -------------------------------------------------------------------------------------


async def test_FR_UI_07_list_returns_the_conversations_of_this_session(
    make_client: Callable[[], httpx.AsyncClient], data: FakeData
) -> None:
    async with make_client() as client:
        response = await client.get("/v1/conversations", headers=cookie())
    assert response.status_code == 200
    body = response.json()
    assert body == [{"id": str(CONV), "title": "Brake recalls", "updated_at": "2026-12-02T10:00:00Z"}]
    assert data.limit_seen == 30


async def test_NFR_PRIV_01_another_session_and_a_missing_cookie_see_an_empty_list(
    make_client: Callable[[], httpx.AsyncClient],
) -> None:
    async with make_client() as client:
        other = await client.get("/v1/conversations", headers=cookie(OTHER))
        anonymous = await client.get("/v1/conversations")
        garbage = await client.get("/v1/conversations", headers=cookie("not a valid id"))
    assert other.json() == [] and anonymous.json() == [] and garbage.json() == []
    assert "set-cookie" not in anonymous.headers  # reading never creates a session


# --- read -------------------------------------------------------------------------------------


async def test_FR_UI_07_conversation_has_messages_with_citations_sources_and_rating(
    make_client: Callable[[], httpx.AsyncClient],
) -> None:
    async with make_client() as client:
        response = await client.get(f"/v1/conversations/{CONV}", headers=cookie())
    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "Brake recalls"
    user, assistant = body["messages"]
    assert user["role"] == "user" and user["filters"] == {"make": "FORD"}
    assert assistant["answer_type"] == "answer" and assistant["rating"] == "up"
    assert assistant["trace_id"] == "t-1"
    # the damaged entry is skipped; the citation of a removed record stays, its card goes
    assert [c["record_id"] for c in assistant["citations"]] == ["recall:23V456000", "recall:GONE"]
    [card] = assistant["sources"]
    assert (card["n"], card["record_id"], card["title"]) == (1, "recall:23V456000", "Brake hose")
    assert card["vehicle_summary"] == "Ford F-150 · 2022" and card["components"] == ["Brakes"]
    assert card["offsets"] == [0, 40] and 0 < len(card["excerpt"]) <= 160
    assert card["date"] == "2023-05-01"


async def test_NFR_PRIV_01_someone_elses_or_unknown_conversation_is_404_in_every_case(
    make_client: Callable[[], httpx.AsyncClient],
) -> None:
    async with make_client() as client:
        responses = [
            await client.get(f"/v1/conversations/{CONV}", headers=cookie(OTHER)),
            await client.get(f"/v1/conversations/{CONV}"),
            await client.get(f"/v1/conversations/{uuid.uuid4()}", headers=cookie()),
            await client.patch(f"/v1/conversations/{CONV}", json={"title": "x"}, headers=cookie(OTHER)),
            await client.delete(f"/v1/conversations/{CONV}", headers=cookie(OTHER)),
            await client.delete(f"/v1/conversations/{CONV}"),
        ]
    assert {r.status_code for r in responses} == {404}
    assert {r.json()["error"]["code"] for r in responses} == {"not_found"}


async def test_NFR_SEC_04_a_conversation_id_that_is_not_a_uuid_is_a_validation_error(
    make_client: Callable[[], httpx.AsyncClient],
) -> None:
    async with make_client() as client:
        response = await client.get("/v1/conversations/not-a-uuid", headers=cookie())
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "validation_error"


# --- rename and delete ------------------------------------------------------------------------


async def test_FR_UI_07_rename_changes_the_title_and_answers_204(
    make_client: Callable[[], httpx.AsyncClient], data: FakeData
) -> None:
    async with make_client() as client:
        response = await client.patch(
            f"/v1/conversations/{CONV}", json={"title": "  My topic  "}, headers=cookie()
        )
    assert response.status_code == 204 and response.content == b""
    assert data.renamed == [(CONV, SESSION, "My topic")]


@pytest.mark.parametrize("body", [{}, {"title": ""}, {"title": "x" * 61}, {"title": "ok", "other": 1}])
async def test_NFR_SEC_04_invalid_rename_requests_are_400(
    make_client: Callable[[], httpx.AsyncClient], data: FakeData, body: dict[str, Any]
) -> None:
    async with make_client() as client:
        response = await client.patch(f"/v1/conversations/{CONV}", json=body, headers=cookie())
    assert response.status_code == 400
    assert data.renamed == []


async def test_FR_UI_07_delete_removes_the_conversation_and_answers_204(
    make_client: Callable[[], httpx.AsyncClient], data: FakeData
) -> None:
    async with make_client() as client:
        response = await client.delete(f"/v1/conversations/{CONV}", headers=cookie())
    assert response.status_code == 204 and response.content == b""
    assert data.deleted == [(CONV, SESSION)]
