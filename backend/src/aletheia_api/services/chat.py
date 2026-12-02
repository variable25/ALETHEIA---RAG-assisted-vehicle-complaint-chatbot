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
from aletheia_api.generation.language import detect_language
from aletheia_api.generation.prompts import PromptStore
from aletheia_api.generation.refusal import refusal_text, suggestions
from aletheia_api.generation.router import classify
from aletheia_api.generation.small_talk import small_talk_reply
from aletheia_api.generation.translate import Translation
from aletheia_api.generation.validation import (
    SentenceSplitter,
    check_sentence,
    has_no_answer_marker,
    strip_no_answer_marker,
)
from aletheia_api.platform.pipeline_config import PipelineConfig
from aletheia_api.repositories.record_repo import CoverageInfo, RecordInfo
from aletheia_api.retrieval.models import (
    Filters,
    NoMatchingRecordsError,
    RetrievalSettings,
    ScoredChunk,
)
from aletheia_api.retrieval.rerank import RankedContext

logger = logging.getLogger(__name__)

EXCERPT_CHARS = 160

MAX_NEAREST = 3  # cards under "Nearest records, not relevant enough"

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
    async def ensure_matching_records(self, filters: Filters) -> None: ...

    async def retrieve(
        self, q: str, q_en: str | None, filters: Filters, cfg: RetrievalSettings | None = None
    ) -> list[ScoredChunk]: ...


class Translator(Protocol):
    async def translate(self, question: str, version: str) -> Translation | None: ...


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
class _Usage:
    """Token usage and cost added up over all attempts of one answer."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_eur: Decimal = Decimal(0)

    def add(self, finished: Finished) -> None:
        self.input_tokens += finished.input_tokens
        self.output_tokens += finished.output_tokens
        self.cost_eur += finished.cost_eur


@dataclass(frozen=True, slots=True)
class _Outcome:
    """The validated answer text (what the client received) and its flags and usage."""

    text: str
    flags: list[Flag]
    input_tokens: int
    output_tokens: int
    cost_eur: Decimal
    insufficient: bool = False  # the model said the sources do not answer the question


def _add(flags: list[Flag], flag: Flag) -> None:
    if flag not in flags:
        flags.append(flag)


def _no_coverage() -> CoverageInfo | None:
    return None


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
        coverage: Callable[[], CoverageInfo | None] = _no_coverage,
        translator: Translator | None = None,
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

    async def stream(self, request: ChatRequest, trace_id: str) -> AsyncGenerator[SseEvent, None]:
        """Events for one question. Expected failures become an ``error`` event, not an exception."""
        cfg = self._config()  # fixed at the start: a later activation does not change a running answer
        filters = request.filters or Filters()
        # FR-GEN-09: small talk is decided first, with no retrieval, no LLM call and no trace spans.
        # The reply language is the one the words show; otherwise the UI language (BE-06 detects it properly).
        route = classify(request.question)
        # FR-LANG-01: the question's own language; a mixed or unclear one follows the UI language.
        ui_language: Language = request.ui_language or "en"
        language: Language = (route.language if route.category else None) or detect_language(
            request.question, ui_language
        )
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
        if route.category is not None:
            logger.info("chat_small_talk", extra={"trace_id": trace_id, "category": route.category})
            yield SseEvent("token", TokenEvent(text=small_talk_reply(route.category, language)))
            yield SseEvent("sources", SourcesEvent())
            yield SseEvent("done", DoneEvent(answer_type="small_talk"))
            return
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
        # UC-02 4a: filters that match nothing end here, before the translation (an LLM call) and any search.
        await self._retriever.ensure_matching_records(filters)
        usage = _Usage()
        q_en: str | None = None
        if language == "de" and self._translator is not None:
            # FR-LANG-03: the full-text index is English; the vector search keeps the German question.
            translation = await self._translator.translate(
                question, cfg.prompt_versions.get("translate", "v1")
            )
            if translation is not None:
                q_en = translation.text
                usage.input_tokens += translation.input_tokens
                usage.output_tokens += translation.output_tokens
                usage.cost_eur += translation.cost_eur
        candidates = await self._retriever.retrieve(question, q_en, filters, cfg.retrieval)
        ranked = await self._ranker.run(question, candidates, cfg.retrieval)
        flags: list[Flag] = ["rerank_fallback"] if ranked.rerank_fallback else []

        if ranked.refuse:
            async for event in self._refusal(filters, language, ranked, flags, candidates):
                yield event
            return

        infos = await asyncio.to_thread(self._records.get_infos, [c.record_id for c in ranked.chunks])
        sources = number_sources(ranked.chunks, infos)
        if not sources:  # the records vanished between the search and the lookup (an ingestion ran)
            async for event in self._refusal(filters, language, ranked, flags, candidates):
                yield event
            return

        system_prompt = self._prompts.get("answer", cfg.prompt_versions["answer"])
        outcome: _Outcome | None = None
        async with aclosing(self._generate(system_prompt, question, language, sources, cfg, usage)) as steps:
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
            async for event in self._refusal(
                filters, language, ranked, flags, [s.chunk for s in sources], llm_called=True
            ):
                yield event
            return

        by_n = {s.n: s for s in sources}
        cited_numbers = [n for n in find_markers(outcome.text) if n in by_n]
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
                        check = check_sentence(sentence, sources)
                        if not check.deliverable:
                            logger.warning(
                                "chat_unknown_identifier",
                                extra={"attempt": attempt, "identifiers": check.unknown_identifiers},
                            )
                            if attempt == 1 and not delivered:
                                restart = True
                                break
                            _add(flags, "sentence_removed")
                            continue
                        if check.invalid_numbers:
                            _add(flags, "invalid_citation")
                        delivered.append(check.text)
                        yield SseEvent("token", TokenEvent(text=check.text))
                    if restart or insufficient:
                        break  # leaving the block closes the stream and cancels the upstream call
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
        yield SseEvent("token", TokenEvent(text=refusal_text(language, coverage)))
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
