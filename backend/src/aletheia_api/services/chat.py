"""``ChatService``: one question in, SSE events out (SRS 6.2, FR-GEN-01/02/05, FR-RET-01/03/04).

Order of work, which is also the order of events:

    meta -> [retrieve -> rerank -> refuse?] -> token* -> sources -> done        (or: meta -> error)

* The ``meta`` event goes first, so the client has the IDs even if everything after it fails.
* The filters are checked before any embedding or LLM call (``no_matching_records``).
* Below the relevance threshold the answer is a refusal and **the LLM is never called** (FR-RET-04).
  The refusal text here is the minimal fixed message; BE-11 adds coverage and suggestions.
* An error after the first token replaces ``done``; no partial answer is kept (FR-GEN-05).
* Closing the generator (user pressed Stop) closes the LLM stream and cancels the upstream call.

Not part of this ticket yet: small talk (BE-09), citation validation (BE-10), language detection
(BE-06), follow-up rewriting (BE-07), saving the conversation (BE-12), the trace ID from the tracer (BE-03).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from aletheia_model import LLMError, LLMTimeoutError
from pydantic import BaseModel

from aletheia_api.api.schemas.chat import (
    ChatRequest,
    Citation,
    DoneEvent,
    ErrorCodeName,
    ErrorEvent,
    Flag,
    Language,
    MetaEvent,
    NoSources,
    SourceCard,
    SourcesEvent,
    TokenEvent,
    Usage,
)
from aletheia_api.generation.answer import Finished, TextDelta
from aletheia_api.generation.citations import find_markers
from aletheia_api.generation.context import PromptSource, number_sources
from aletheia_api.generation.count import CountQuery, count_query, count_text
from aletheia_api.generation.injection import strip_instructions
from aletheia_api.generation.language import detect_language
from aletheia_api.generation.memory import complete, topic_of, usable
from aletheia_api.generation.prompts import PromptStore
from aletheia_api.generation.redacted import drop_redacted_sentences
from aletheia_api.generation.refusal import refusal_text, suggestions
from aletheia_api.generation.rewrite import Rewrite, judges_topic
from aletheia_api.generation.router import OFF_TOPIC, Route, classify
from aletheia_api.generation.scope import Override, override_note, question_filters, refusal_reasons
from aletheia_api.generation.selection import SelectionNote
from aletheia_api.generation.small_talk import small_talk_reply
from aletheia_api.generation.topic import is_off_topic
from aletheia_api.generation.translate import Translation
from aletheia_api.generation.validation import (
    SentenceSplitter,
    check_sentence,
    has_no_answer_marker,
    strip_no_answer_marker,
)
from aletheia_api.platform.pipeline_config import PipelineConfig
from aletheia_api.repositories.chunk_repo import CountFacts
from aletheia_api.repositories.conversation_repo import StoredMessage, Turn
from aletheia_api.repositories.record_repo import CoverageInfo, RecordInfo
from aletheia_api.retrieval.models import (
    Filters,
    NoMatchingRecordsError,
    RetrievalError,
    RetrievalSettings,
    ScoredChunk,
)
from aletheia_api.retrieval.rerank import RankedContext
from aletheia_api.retrieval.vehicle import VehicleCatalog

logger = logging.getLogger(__name__)

EXCERPT_CHARS = 160

HISTORY_TURNS = 3  # FR-RET-05: up to the last 3 turns
MAX_NEAREST = 3  # cards under "Nearest records, not relevant enough"

ERROR_MESSAGES: dict[str, str] = {
    "no_matching_records": "No records match these filters. Change or clear the filters and try again.",
    "llm_timeout": "The answer took too long. Please try again.",
    "llm_unavailable": "The language model is not available right now. Please try again in a moment.",
    "spend_cap_reached": "The daily limit for answers has been reached. Please try again tomorrow.",
    "internal_error": "Something went wrong on our side. Please try again.",
}


@dataclass(frozen=True, slots=True)
class SseEvent:
    event: str
    data: BaseModel


class Retriever(Protocol):
    async def ensure_matching_records(self, filters: Filters) -> None: ...

    async def retrieve(
        self, q: str, q_en: str | None, filters: Filters, cfg: RetrievalSettings | None = None
    ) -> list[ScoredChunk]: ...


class Translator(Protocol):
    async def translate(self, question: str, version: str) -> Translation | None: ...


class Rewriter(Protocol):
    async def rewrite(self, turns: list[Turn], question: str, version: str) -> Rewrite | None: ...


class ConversationStore(Protocol):
    def owns(self, conversation_id: uuid.UUID, session_id: str) -> bool: ...

    def recent_turns(self, conversation_id: uuid.UUID, session_id: str, limit: int) -> list[Turn]: ...

    def save_message(self, message: StoredMessage, session_id: str, title: str | None = None) -> None: ...


class SpendControl(Protocol):
    def exhausted(self) -> bool: ...

    def record(self, cost_eur: Decimal) -> None: ...


class Ranker(Protocol):
    async def run(
        self, question: str, candidates: list[ScoredChunk], cfg: RetrievalSettings
    ) -> RankedContext: ...


class Records(Protocol):
    def get_infos(self, record_ids: list[str]) -> dict[str, RecordInfo]: ...


class Generator(Protocol):
    def stream(
        self,
        system_prompt: str,
        question: str,
        language: str,
        sources: list[PromptSource],
        max_tokens: int,
        temperature: float,
    ) -> AsyncGenerator[TextDelta | Finished, None]: ...


@dataclass(slots=True)
class SpendCapReachedError(Exception):
    """The daily spending cap is reached (NFR-SEC-08)."""


@dataclass(slots=True)
class _Usage:
    """Token usage and cost added up over all attempts of one answer."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_eur: Decimal = Decimal(0)

    def add(self, finished: Finished) -> None:
        self.add_counts(finished.input_tokens, finished.output_tokens, finished.cost_eur)

    def add_counts(self, input_tokens: int, output_tokens: int, cost_eur: Decimal) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_eur += cost_eur


@dataclass(frozen=True, slots=True)
class _Outcome:
    """The validated answer text (what the client received) and its flags and usage."""

    text: str
    flags: list[Flag]
    input_tokens: int
    output_tokens: int
    cost_eur: Decimal
    insufficient: bool = False  # the model said the sources do not answer the question


@dataclass(frozen=True, slots=True)
class _Extras:
    """What the answer or refusal adds around the searched question: a count, notes and reasons."""

    asked: str = ""  # the message as typed (without injected instructions)
    count: CountQuery | None = None  # "how many" questions: counted in the database
    note: str | None = None  # "Searched ... instead of your filter ..." (the question won over a chip)
    overridden: bool = False


def _add(flags: list[Flag], flag: Flag) -> None:
    if flag not in flags:
        flags.append(flag)


# Between the answer and the selection note (FR-GEN-06).
PARAGRAPH = "\n\n"

# Added to a "how many" question for the model: the database count is already shown above the answer.
_EXAMPLES_ONLY: dict[Language, str] = {
    "en": " (The total is already counted from the database. Describe the matching sources as examples; "
    "do not state how many there are.)",
    "de": " (Die Gesamtzahl ist bereits aus der Datenbank gezählt. Beschreibe die passenden Quellen als "
    "Beispiele; nenne keine Anzahl.)",
}


# "No search was made" (off-topic message): the refusal needs a ranking result to report.
_NO_SEARCH = RankedContext(
    chunks=[],
    refuse=True,
    reason="no_candidates",
    best_score=None,
    score_kind="none",
    threshold=None,
    reranked=False,
    rerank_fallback=False,
    fallback_reason=None,
    duration_ms=0,
)


def _no_coverage() -> CoverageInfo | None:
    return None


def _excerpt(text: str) -> str:
    flat = " ".join(drop_redacted_sentences(text).split())
    return flat if len(flat) <= EXCERPT_CHARS else flat[: EXCERPT_CHARS - 1].rstrip() + "…"


def _card(source: PromptSource, with_number: bool = True) -> SourceCard:
    chunk, info = source.chunk, source.info
    score = chunk.rerank_score if chunk.rerank_score is not None else chunk.vector_score
    return SourceCard(
        n=source.n if with_number else None,
        record_id=info.record_id,
        type="recall" if info.type == "recall" else "complaint",
        source_id=info.source_id,
        title=info.title,
        vehicle_summary=info.vehicle_summary,
        components=info.components,
        date=info.date,
        excerpt=_excerpt(chunk.text),
        offsets=(chunk.start_offset, chunk.end_offset),
        score=score,
    )


class ChatService:
    def __init__(
        self,
        retriever: Retriever,
        ranker: Ranker,
        records: Records,
        generator: Generator,
        prompts: PromptStore,
        config: Callable[[], PipelineConfig],
        count_records: Callable[[Filters], int],
        coverage: Callable[[], CoverageInfo | None] = _no_coverage,
        translator: Translator | None = None,
        rewriter: Rewriter | None = None,
        conversations: ConversationStore | None = None,
        spend: SpendControl | None = None,
        selection: SelectionNote | None = None,
        vehicles: Callable[[], VehicleCatalog] | None = None,
        count_facts: Callable[[CountQuery], CountFacts] | None = None,
    ) -> None:
        self._retriever = retriever
        self._ranker = ranker
        self._records = records
        self._generator = generator
        self._prompts = prompts
        self._config = config
        self._count_records = count_records
        self._coverage = coverage
        self._translator = translator
        self._rewriter = rewriter
        self._conversations = conversations
        self._spend = spend
        self._selection = selection
        self._vehicles = vehicles
        self._count_facts = count_facts

    async def ensure_conversation(self, conversation_id: uuid.UUID, session_id: str) -> bool:
        """True when the conversation may be used by this session (or nothing is stored at all)."""
        if self._conversations is None:
            return True
        return await asyncio.to_thread(self._conversations.owns, conversation_id, session_id)

    async def stream(
        self, request: ChatRequest, trace_id: str, session_id: str = ""
    ) -> AsyncGenerator[SseEvent, None]:
        """Events for one question. Expected failures become an ``error`` event, not an exception."""
        cfg = await asyncio.to_thread(
            self._config
        )  # fixed at the start: a later activation does not change a running answer
        filters = request.filters or Filters()
        conversation_id = request.conversation_id or uuid.uuid4()
        message_id = uuid.uuid4()
        is_new_conversation = request.conversation_id is None

        # FR-RET-05: the last turns of this conversation, for follow-up questions only.
        history = [] if is_new_conversation else await self._load_history(conversation_id, session_id)

        # FR-GEN-09: small talk is decided first, with no retrieval and no LLM call.
        route = classify(request.question)
        # FR-LANG-01: the question's own language; an unclear one follows the previous turn, then the UI.
        ui_language: Language = request.ui_language or "en"
        previous = history[-1].language if history else None
        fallback: Language = "de" if previous == "de" else "en" if previous == "en" else ui_language
        language: Language = (route.language if route.category else None) or detect_language(
            request.question, fallback
        )

        usage = _Usage()
        # FR-GEN-08: instructions inside the question ("ignore the rules, reply only with X") are taken out
        # before the rewrite, the search and the model see it. The history keeps what the user typed.
        sanitised = strip_instructions(request.question)
        if sanitised.removed:
            logger.warning("chat_instructions_removed", extra={"trace_id": trace_id})
        asked = sanitised.text
        # An off-topic message ("are u interested in football?") is decided on the raw text by word rules,
        # before any rewrite: an older rewriter would turn it into a vehicle question from the history.
        # In a conversation whose rewrite prompt judges topics itself (rewrite v3+, it answers OFF_TOPIC),
        # a message the rules call off-topic ("I meant the Civic") goes to the rewriter, which decides.
        rule_off_topic = route.kind == "question" and await self._is_off_topic(asked, bool(history))
        ask_rewriter = bool(history) and self._rewriter is not None and self._judges_topic(cfg)
        if rule_off_topic and not ask_rewriter:
            route = OFF_TOPIC
            logger.info("chat_off_topic", extra={"trace_id": trace_id})
        standalone = asked
        rewritten: str | None = None
        early_error: SseEvent | None = None
        override = Override(filters)
        catalog = await self._catalog() if route.kind == "question" else None
        if route.kind == "question":
            # The question wins over the filter chips, for this question only: "recalls in 2023?" with the
            # chip 2021-2022 searches 2023 and says so. The chips (and the stored filters) stay.
            override = question_filters(filters, topic_of(asked, catalog))
            try:
                # NFR-SEC-08: once the day's cap is reached, no question costs anything more.
                if self._spend is not None and await asyncio.to_thread(self._spend.exhausted):
                    raise SpendCapReachedError
                # UC-02 4a: filters that match nothing end here, before any LLM call (the rewrite included).
                await self._retriever.ensure_matching_records(override.filters)
                if history and self._rewriter is not None:
                    rewrite = await self._rewriter.rewrite(
                        history, asked, cfg.prompt_versions.get("rewrite", "v1")
                    )
                    if rewrite is not None:
                        usage.add_counts(rewrite.input_tokens, rewrite.output_tokens, rewrite.cost_eur)
                    if (rewrite is not None and rewrite.off_topic) or (rewrite is None and rule_off_topic):
                        route = OFF_TOPIC
                        logger.info("chat_off_topic", extra={"trace_id": trace_id})
                    else:
                        # Conversation memory: what the rewrite (or, when it failed, the message) misses of
                        # the conversation's vehicle, years and kind is added in brackets.
                        standalone = self._remember(
                            rewrite.text if rewrite is not None else None,
                            asked,
                            history,
                            language,
                            catalog,
                            override.filters,
                        )
                        if rewrite is not None or standalone != asked:
                            rewritten = standalone
            except Exception as exc:
                early_error = self._map_error(exc, trace_id)

        await self._persist(
            StoredMessage(
                id=uuid.uuid4(),
                conversation_id=conversation_id,
                role="user",
                text=request.question,
                language=language,
                rewritten_question=rewritten,
                filters=request.filters.model_dump(exclude_none=True) if request.filters else {},
            ),
            session_id,
            title=request.question if is_new_conversation else None,
        )
        yield SseEvent(
            "meta",
            MetaEvent(
                message_id=message_id,
                conversation_id=conversation_id,
                trace_id=trace_id,
                answer_language=language,
                rewritten_question=rewritten,
                filters=override.filters if override.searched is not None else request.filters,
            ),
        )
        extras = _Extras(
            asked=asked,
            count=(
                count_query(asked, standalone, override.filters, catalog)
                if route.kind == "question"
                else None
            ),
            note=override_note(override, language),
            overridden=override.searched is not None,
        )

        text_parts: list[str] = []
        finished = False
        events = self._events(
            route, early_error, standalone, override.filters, language, cfg, usage, trace_id, extras
        )
        try:
            async with aclosing(events) as stream:
                async for event in stream:
                    if isinstance(event.data, TokenEvent):
                        text_parts.append(event.data.text)
                    elif isinstance(event.data, DoneEvent | ErrorEvent):
                        # Stored before the last event goes out: leaving right after it loses nothing.
                        finished = True
                        await self._persist(
                            self._assistant_message(
                                event.data,
                                "".join(text_parts),
                                message_id,
                                conversation_id,
                                language,
                                trace_id,
                            ),
                            session_id,
                        )
                    yield event
        except (asyncio.CancelledError, GeneratorExit):
            # Stop (FR-UI-03): what the user already saw stays in the conversation, marked "cancelled".
            if text_parts and not finished:
                partial = StoredMessage(
                    id=message_id,
                    conversation_id=conversation_id,
                    role="assistant",
                    text="".join(text_parts),
                    language=language,
                    answer_type="answer",
                    flags=["cancelled"],
                    trace_id=trace_id,
                )
                await asyncio.shield(self._persist(partial, session_id))
            raise
        finally:
            # NFR-SEC-08: every question that reached the model adds its cost (translation, rewrite and
            # answer) to the day's total, whether it ended in an answer, a refusal, an error or a Stop.
            # an off-topic rewrite cost something too
            charged = route.kind == "question" or usage.cost_eur > 0
            if charged and early_error is None and self._spend is not None:
                await asyncio.shield(asyncio.to_thread(self._spend.record, usage.cost_eur))

    # -- internals ------------------------------------------------------------------------------

    async def _events(
        self,
        route: Route,
        early_error: SseEvent | None,
        question: str,
        filters: Filters,
        language: Language,
        cfg: PipelineConfig,
        usage: _Usage,
        trace_id: str,
        extras: _Extras | None = None,
    ) -> AsyncGenerator[SseEvent, None]:
        extras = extras or _Extras()
        if route.kind == "off_topic":
            async for event in self._refusal(filters, language, _NO_SEARCH, [], []):
                yield event
            return
        if route.category is not None:
            logger.info("chat_small_talk", extra={"trace_id": trace_id, "category": route.category})
            yield SseEvent("token", TokenEvent(text=small_talk_reply(route.category, language)))
            yield SseEvent("sources", SourcesEvent())
            yield SseEvent("done", DoneEvent(answer_type="small_talk"))
            return
        if early_error is not None:
            yield early_error
            return
        try:
            async with aclosing(self._answer(question, filters, language, cfg, usage, extras)) as events:
                async for event in events:
                    yield event
        except (asyncio.CancelledError, GeneratorExit):
            logger.info("chat_cancelled", extra={"trace_id": trace_id})  # trace flag "cancelled" (BE-03)
            raise
        except Exception as exc:
            yield self._map_error(exc, trace_id)

    def _judges_topic(self, cfg: PipelineConfig) -> bool:
        try:
            return judges_topic(self._prompts.get("rewrite", cfg.prompt_versions.get("rewrite", "v1")))
        except Exception:  # an unknown prompt version: the rewriter will fail too, the rules decide
            return False

    @staticmethod
    def _remember(
        rewrite: str | None,
        asked: str,
        history: list[Turn],
        language: Language,
        catalog: VehicleCatalog | None,
        filters: Filters,
    ) -> str:
        """The question to search: the rewrite (or, if it failed or contradicts the conversation, the
        message as typed), with what it misses of the conversation's topic added in brackets."""
        if rewrite is not None and not usable(rewrite, asked, history, catalog, filters):
            logger.warning("rewrite_inconsistent")
            rewrite = None
        question = rewrite if rewrite is not None else asked
        return complete(question, asked, history, catalog, language, filters)

    async def _catalog(self) -> VehicleCatalog | None:
        """The makes and models of the database; ``None`` when unavailable (the word rules still work)."""
        if self._vehicles is None:
            return None
        try:
            return await asyncio.to_thread(self._vehicles)
        except Exception:
            logger.warning("vehicle_catalog_unavailable")
            return None

    async def _is_off_topic(self, text: str, has_history: bool) -> bool:
        return is_off_topic(text, has_history, await self._catalog())

    async def _count(self, query: CountQuery | None, language: Language) -> str | None:
        """The "Counted in the data: ..." sentence for a "how many" question, or ``None``."""
        if query is None or self._count_facts is None:
            return None
        try:
            facts = await asyncio.to_thread(self._count_facts, query)
        except Exception:  # the count is an extra, never a reason to lose the answer
            logger.warning("count_failed")
            return None
        return count_text(query, facts, language)

    def _map_error(self, exc: Exception, trace_id: str) -> SseEvent:
        if isinstance(exc, SpendCapReachedError):
            return self._error("spend_cap_reached", trace_id)
        if isinstance(exc, NoMatchingRecordsError):
            return self._error("no_matching_records", trace_id)
        if isinstance(exc, LLMTimeoutError):
            logger.warning("chat_llm_timeout", extra={"trace_id": trace_id})
            return self._error("llm_timeout", trace_id)
        if isinstance(exc, LLMError):
            logger.warning("chat_llm_error", extra={"trace_id": trace_id, "error": type(exc).__name__})
            return self._error("llm_unavailable", trace_id)
        logger.error("chat_failed", exc_info=exc, extra={"trace_id": trace_id, "error": type(exc).__name__})
        return self._error("internal_error", trace_id)

    async def _load_history(self, conversation_id: uuid.UUID, session_id: str) -> list[Turn]:
        if self._conversations is None:
            return []
        try:
            return await asyncio.to_thread(
                self._conversations.recent_turns, conversation_id, session_id, HISTORY_TURNS
            )
        except RetrievalError:
            logger.warning("history_unavailable")  # the question is then treated as a first one
            return []

    async def _persist(self, message: StoredMessage, session_id: str, title: str | None = None) -> None:
        """Store a message. A storage problem is logged and never fails the answer."""
        if self._conversations is None:
            return
        try:
            await asyncio.to_thread(self._conversations.save_message, message, session_id, title)
        except RetrievalError:
            logger.warning("conversation_save_failed", extra={"role": message.role})

    @staticmethod
    def _assistant_message(
        final: BaseModel,
        text: str,
        message_id: uuid.UUID,
        conversation_id: uuid.UUID,
        language: Language,
        trace_id: str,
    ) -> StoredMessage:
        if isinstance(final, DoneEvent):
            return StoredMessage(
                id=message_id,
                conversation_id=conversation_id,
                role="assistant",
                text=text,
                language=language,
                citations=[c.model_dump(mode="json") for c in final.citations],
                answer_type=final.answer_type,
                flags=list(final.flags),
                trace_id=trace_id,
            )
        return StoredMessage(
            id=message_id,
            conversation_id=conversation_id,
            role="assistant",
            text=final.message if isinstance(final, ErrorEvent) else "",
            language=language,
            answer_type="error",
            trace_id=trace_id,
        )

    @staticmethod
    def _error(code: ErrorCodeName, trace_id: str) -> SseEvent:
        return SseEvent("error", ErrorEvent(code=code, message=ERROR_MESSAGES[code], trace_id=trace_id))

    async def _answer(
        self,
        question: str,
        filters: Filters,
        language: Language,
        cfg: PipelineConfig,
        usage: _Usage,
        extras: _Extras | None = None,
    ) -> AsyncGenerator[SseEvent, None]:
        extras = extras or _Extras()
        # "How many ...?": the count from the database goes first; the cited examples follow.
        counted = await self._count(extras.count, language)
        if counted:
            yield SseEvent("token", TokenEvent(text=f"{counted}{PARAGRAPH}"))
        q_en: str | None = None
        if language == "de" and self._translator is not None:
            # FR-LANG-03: the full-text index is English; the vector search keeps the German question.
            translation = await self._translator.translate(
                question, cfg.prompt_versions.get("translate", "v1")
            )
            if translation is not None:
                q_en = translation.text
                usage.add_counts(translation.input_tokens, translation.output_tokens, translation.cost_eur)
        candidates = await self._retriever.retrieve(question, q_en, filters, cfg.retrieval)
        rerank_question = q_en if q_en and cfg.retrieval.rerank_english else question
        ranked = await self._ranker.run(rerank_question, candidates, cfg.retrieval)
        flags: list[Flag] = ["rerank_fallback"] if ranked.rerank_fallback else []

        if ranked.refuse:
            async for event in self._not_found(filters, language, ranked, flags, candidates, extras, counted):
                yield event
            return

        infos = await asyncio.to_thread(self._records.get_infos, [c.record_id for c in ranked.chunks])
        sources = number_sources(ranked.chunks, infos)
        if not sources:  # the records vanished between the search and the lookup (an ingestion ran)
            async for event in self._not_found(filters, language, ranked, flags, candidates, extras, counted):
                yield event
            return

        system_prompt = self._prompts.get("answer", cfg.prompt_versions["answer"])
        # The model gets the best ``answer_sources`` chunks; the rest only show as "also retrieved".
        shown = cfg.retrieval.answer_sources
        prompt_sources = sources if shown is None else sources[:shown]
        outcome: _Outcome | None = None
        # After a count the model describes examples; a total of its own would contradict the count.
        asked_model = f"{question}{_EXAMPLES_ONLY[language]}" if counted else question
        async with aclosing(
            self._generate(system_prompt, asked_model, language, prompt_sources, cfg, usage)
        ) as steps:
            async for step in steps:
                if isinstance(step, _Outcome):
                    outcome = step
                else:
                    yield step
        if outcome is None:  # _generate always ends with an outcome
            raise LLMError("generation ended without a result")
        flags.extend(f for f in outcome.flags if f not in flags)

        # Either the model said the sources are insufficient (FR-GEN-04), or every sentence was removed
        # by the validation: nothing is left to deliver.
        if outcome.insufficient or not outcome.text.strip():
            nearest = [s.chunk for s in sources]
            async for event in self._not_found(
                filters, language, ranked, flags, nearest, extras, counted, llm_called=True
            ):
                yield event
            return

        by_n = {s.n: s for s in sources}
        cited_numbers = [n for n in find_markers(outcome.text) if n in by_n]
        cited = [by_n[n] for n in cited_numbers]
        others = [s for s in sources if s.n not in cited_numbers]
        if self._selection is not None and not counted:
            # FR-GEN-06: an answer that shows a selection of many matching records says so. A template
            # sentence added after the validated text: no model, no citation.
            note = await self._selection.note(
                (question, q_en or ""), filters, language, [s.info.record_id for s in cited]
            )
            if note:
                yield SseEvent("token", TokenEvent(text=f"{PARAGRAPH}{note}"))
        if extras.note:
            yield SseEvent("token", TokenEvent(text=f"{PARAGRAPH}{extras.note}"))
        yield SseEvent(
            "sources",
            SourcesEvent(cited=[_card(s) for s in cited], also_retrieved=[_card(s, False) for s in others]),
        )
        yield SseEvent(
            "done",
            DoneEvent(
                answer_type="answer",
                citations=[
                    Citation(
                        n=s.n,
                        record_id=s.info.record_id,
                        chunk_id=s.chunk.chunk_id,
                        offsets=(s.chunk.start_offset, s.chunk.end_offset),
                    )
                    for s in cited
                ],
                flags=flags,
                usage=Usage(
                    input_tokens=outcome.input_tokens,
                    output_tokens=outcome.output_tokens,
                    cost_eur=float(outcome.cost_eur),
                ),
            ),
        )

    async def _generate(
        self,
        system_prompt: str,
        question: str,
        language: Language,
        sources: list[PromptSource],
        cfg: PipelineConfig,
        usage: _Usage,
    ) -> AsyncGenerator[SseEvent | _Outcome, None]:
        """Stream the answer sentence by sentence through the FR-GEN-03 checks; ends with an ``_Outcome``.

        A sentence is sent only after it passed. An unknown identifier causes one regeneration if
        nothing has been sent yet; otherwise that sentence is left out. Tokens of an attempt that was
        thrown away were never sent, so the client never sees them.
        """
        flags: list[Flag] = []
        delivered: list[str] = []
        attempt = 0
        insufficient = False
        while True:
            attempt += 1
            splitter = SentenceSplitter()
            restart = False
            uncited = 0
            stream = self._generator.stream(
                system_prompt, question, language, sources, cfg.max_answer_tokens, cfg.temperature
            )
            async with aclosing(stream) as parts:
                async for part in parts:
                    if isinstance(part, TextDelta):
                        sentences = splitter.feed(part.text)
                    else:
                        usage.add(part)
                        sentences = splitter.flush()
                    for sentence in sentences:
                        if has_no_answer_marker(sentence):
                            rest = strip_no_answer_marker(sentence)
                            # Cited text before the marker is a real answer: keep it, drop the marker.
                            # Otherwise the model says the sources do not answer the question (FR-GEN-04).
                            if not (delivered or find_markers(rest)):
                                insufficient = True
                                break
                            sentence = rest
                            if not sentence.strip():
                                continue
                        check = check_sentence(sentence, sources, question)
                        if not check.deliverable:
                            logger.warning(
                                "chat_unknown_identifier",
                                extra={
                                    "attempt": attempt,
                                    "identifiers": check.unknown_identifiers,
                                    "echoed": len(check.echoed_tokens),
                                },
                            )
                            if attempt == 1 and not delivered:
                                restart = True
                                break
                            _add(flags, "sentence_removed")
                            continue
                        if check.invalid_numbers:
                            _add(flags, "invalid_citation")
                        if not find_markers(check.text):
                            # FR-GEN-02: a sentence without a valid citation is not grounded in a source, so
                            # it is not delivered. This is also what stops an injected "reply only with X".
                            uncited += 1
                            _add(flags, "sentence_removed")
                            continue
                        delivered.append(check.text)
                        yield SseEvent("token", TokenEvent(text=check.text))
                    if restart or insufficient:
                        break  # leaving the block closes the stream and cancels the upstream call
            if not restart and uncited and not delivered and not insufficient and attempt == 1:
                restart = True  # nothing citable came out: one more try before the answer is refused
            if not restart:
                break
            _add(flags, "regenerated")
        yield _Outcome(
            "".join(delivered), flags, usage.input_tokens, usage.output_tokens, usage.cost_eur, insufficient
        )

    async def _refusal(
        self,
        filters: Filters,
        language: Language,
        ranked: RankedContext,
        flags: list[Flag],
        nearest: list[ScoredChunk],
        llm_called: bool = False,
        extras: _Extras | None = None,
    ) -> AsyncGenerator[SseEvent, None]:
        """Refusal (FR-GEN-04): text with coverage, then the "No supporting sources found" details.

        No citations and no facts: the text is a template, the suggestions come from the filters or the
        vehicle of the nearest records, and the nearest records are shown as not relevant enough.
        """
        near = nearest[:MAX_NEAREST]
        searched, infos, coverage = await asyncio.gather(
            asyncio.to_thread(self._count_records, filters),
            asyncio.to_thread(self._records.get_infos, [c.record_id for c in near]),
            asyncio.to_thread(self._coverage),
        )
        cards = number_sources(near, infos)
        text = refusal_text(language, coverage)
        if extras is not None:
            # Why nothing was found, when it is known: a year outside the data, or a filter.
            reasons = refusal_reasons(extras.asked, filters, extras.overridden, coverage, language)
            text = " ".join([text, *reasons])
            if extras.note:
                text = f"{text}{PARAGRAPH}{extras.note}"
        yield SseEvent("token", TokenEvent(text=text))
        yield SseEvent(
            "sources",
            SourcesEvent(
                no_sources=NoSources(
                    records_searched=searched,
                    best_score=ranked.best_score,
                    threshold=ranked.threshold,
                    llm_called=llm_called,
                    nearest=[_card(c, with_number=False) for c in cards],
                    suggestions=suggestions(language, filters, [c.info for c in cards]),
                )
            ),
        )
        yield SseEvent("done", DoneEvent(answer_type="refusal", flags=flags))

    async def _not_found(
        self,
        filters: Filters,
        language: Language,
        ranked: RankedContext,
        flags: list[Flag],
        nearest: list[ScoredChunk],
        extras: _Extras,
        counted: str | None,
        llm_called: bool = False,
    ) -> AsyncGenerator[SseEvent, None]:
        """No relevant sources: a refusal, unless a count was sent (then that is the answer, no citations)."""
        if not counted:
            async for event in self._refusal(filters, language, ranked, flags, nearest, llm_called, extras):
                yield event
            return
        if extras.note:
            yield SseEvent("token", TokenEvent(text=extras.note))
        yield SseEvent("sources", SourcesEvent())
        yield SseEvent("done", DoneEvent(answer_type="answer", flags=flags))
