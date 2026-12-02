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
from aletheia_api.generation.prompts import PromptStore
from aletheia_api.platform.pipeline_config import PipelineConfig
from aletheia_api.repositories.record_repo import RecordInfo
from aletheia_api.retrieval.models import (
    Filters,
    NoMatchingRecordsError,
    RetrievalSettings,
    ScoredChunk,
)
from aletheia_api.retrieval.rerank import RankedContext

logger = logging.getLogger(__name__)

EXCERPT_CHARS = 160

REFUSAL_TEXT: dict[str, str] = {
    "en": "I can't answer that from the recall and complaint data I have. Try another question about "
    "recalls or complaints for a specific make, model or component.",
    "de": "Das kann ich mit den vorhandenen Rückruf- und Beschwerdedaten nicht beantworten. Stellen Sie "
    "gern eine andere Frage zu Rückrufen oder Beschwerden für eine bestimmte Marke, ein Modell "
    "oder eine Komponente.",
}

ERROR_MESSAGES: dict[str, str] = {
    "no_matching_records": "No records match these filters. Change or clear the filters and try again.",
    "llm_timeout": "The answer took too long. Please try again.",
    "llm_unavailable": "The language model is not available right now. Please try again in a moment.",
    "internal_error": "Something went wrong on our side. Please try again.",
}


@dataclass(frozen=True, slots=True)
class SseEvent:
    event: str
    data: BaseModel


class Retriever(Protocol):
    async def retrieve(
        self, q: str, q_en: str | None, filters: Filters, cfg: RetrievalSettings | None = None
    ) -> list[ScoredChunk]: ...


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


def _excerpt(text: str) -> str:
    flat = " ".join(text.split())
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
    ) -> None:
        self._retriever = retriever
        self._ranker = ranker
        self._records = records
        self._generator = generator
        self._prompts = prompts
        self._config = config
        self._count_records = count_records

    async def stream(self, request: ChatRequest, trace_id: str) -> AsyncGenerator[SseEvent, None]:
        """Events for one question. Expected failures become an ``error`` event, not an exception."""
        cfg = self._config()  # fixed at the start: a later activation does not change a running answer
        filters = request.filters or Filters()
        language: Language = request.ui_language or "en"
        yield SseEvent(
            "meta",
            MetaEvent(
                message_id=uuid.uuid4(),
                conversation_id=request.conversation_id or uuid.uuid4(),
                trace_id=trace_id,
                answer_language=language,
                filters=request.filters,
            ),
        )
        try:
            async with aclosing(self._answer(request.question, filters, language, cfg)) as events:
                async for event in events:
                    yield event
        except NoMatchingRecordsError:
            yield self._error("no_matching_records", trace_id)
        except LLMTimeoutError:
            logger.warning("chat_llm_timeout", extra={"trace_id": trace_id})
            yield self._error("llm_timeout", trace_id)
        except LLMError as exc:
            logger.warning("chat_llm_error", extra={"trace_id": trace_id, "error": type(exc).__name__})
            yield self._error("llm_unavailable", trace_id)
        except (asyncio.CancelledError, GeneratorExit):
            logger.info("chat_cancelled", extra={"trace_id": trace_id})  # trace flag "cancelled" (BE-03)
            raise
        except Exception as exc:
            logger.exception("chat_failed", extra={"trace_id": trace_id, "error": type(exc).__name__})
            yield self._error("internal_error", trace_id)

    # -- internals ------------------------------------------------------------------------------

    @staticmethod
    def _error(code: ErrorCodeName, trace_id: str) -> SseEvent:
        return SseEvent("error", ErrorEvent(code=code, message=ERROR_MESSAGES[code], trace_id=trace_id))

    async def _answer(
        self, question: str, filters: Filters, language: Language, cfg: PipelineConfig
    ) -> AsyncGenerator[SseEvent, None]:
        candidates = await self._retriever.retrieve(question, None, filters, cfg.retrieval)
        ranked = await self._ranker.run(question, candidates, cfg.retrieval)
        flags: list[Flag] = ["rerank_fallback"] if ranked.rerank_fallback else []

        if ranked.refuse:
            async for event in self._refusal(filters, language, ranked, flags):
                yield event
            return

        infos = await asyncio.to_thread(self._records.get_infos, [c.record_id for c in ranked.chunks])
        sources = number_sources(ranked.chunks, infos)
        if not sources:  # the records vanished between the search and the lookup (an ingestion ran)
            async for event in self._refusal(filters, language, ranked, flags):
                yield event
            return

        system_prompt = self._prompts.get("answer", cfg.prompt_versions["answer"])
        finished: Finished | None = None
        generation = self._generator.stream(
            system_prompt, question, language, sources, cfg.max_answer_tokens, cfg.temperature
        )
        async with aclosing(generation) as parts:
            async for part in parts:
                if isinstance(part, TextDelta):
                    yield SseEvent("token", TokenEvent(text=part.text))
                else:
                    finished = part
        if finished is None:  # the generator always ends with Finished
            raise LLMError("generation ended without a result")

        by_n = {s.n: s for s in sources}
        cited_numbers = [n for n in find_markers(finished.text) if n in by_n]
        cited = [by_n[n] for n in cited_numbers]
        others = [s for s in sources if s.n not in cited_numbers]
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
                    input_tokens=finished.input_tokens,
                    output_tokens=finished.output_tokens,
                    cost_eur=float(finished.cost_eur),
                ),
            ),
        )

    async def _refusal(
        self, filters: Filters, language: Language, ranked: RankedContext, flags: list[Flag]
    ) -> AsyncGenerator[SseEvent, None]:
        searched = await asyncio.to_thread(self._count_records, filters)
        yield SseEvent("token", TokenEvent(text=REFUSAL_TEXT[language]))
        yield SseEvent(
            "sources",
            SourcesEvent(
                no_sources=NoSources(
                    records_searched=searched,
                    best_score=ranked.best_score,
                    threshold=ranked.threshold,
                    llm_called=False,
                )
            ),
        )
        yield SseEvent("done", DoneEvent(answer_type="refusal", flags=flags))
