"use client";

import { AlertCircle, Clock, Info, RotateCcw, ThumbsDown, ThumbsUp, Zap } from "lucide-react";
import { useState, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import { sendFeedback } from "@/lib/api";
import { describeFilters, knownCitations, splitCitations } from "@/lib/citations";
import { useI18n } from "@/lib/i18n";
import type { ChatMessage } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { CitationChip } from "./sources";
import { Orb } from "./common";

export function UserBubble({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[520px] whitespace-pre-wrap rounded-[18px] rounded-br-[6px] bg-ink px-4 py-2.5 text-[15px] leading-[23px] text-surface">
        {text}
      </div>
    </div>
  );
}

/** Answer text as sanitised Markdown (react-markdown drops raw HTML) with [n] markers as chips (FR-GEN-05). */
function AnswerText({
  message,
  activeN,
  onCite,
  onHover,
}: {
  message: ChatMessage;
  activeN: number | null;
  onCite: (n: number) => void;
  onHover: (n: number | null) => void;
}) {
  const known = new Set((message.sources?.cited ?? []).map((c) => c.n ?? -1));
  const { t } = useI18n();
  const titleFor = (n: number) => {
    const card = message.sources?.cited.find((c) => c.n === n);
    return card ? `${t(card.type === "recall" ? "sources.recall" : "sources.complaint")} ${card.source_id}` : "";
  };
  const withChips = (children: ReactNode): ReactNode => {
    if (typeof children === "string") {
      return knownCitations(splitCitations(children), known).map((part, index) =>
        part.kind === "text" ? (
          part.text
        ) : (
          <CitationChip key={index} n={part.n} title={titleFor(part.n)} active={activeN === part.n} onActivate={onCite} onHover={onHover} />
        ),
      );
    }
    if (Array.isArray(children)) return children.map((child, i) => <span key={i}>{withChips(child)}</span>);
    return children;
  };
  return (
    <div className="answer text-[15px] leading-[23px]" lang={message.language}>
      <ReactMarkdown
        components={{
          p: ({ children }) => <p>{withChips(children)}</p>,
          li: ({ children }) => <li>{withChips(children)}</li>,
          a: ({ children, href }) => (
            <a href={href} className="text-terracotta underline" target="_blank" rel="noreferrer noopener">
              {children}
            </a>
          ),
        }}
      >
        {message.text}
      </ReactMarkdown>
    </div>
  );
}

function ErrorCard({ message, onRetry, onClearFilters }: { message: ChatMessage; onRetry: () => void; onClearFilters: () => void }) {
  const { t } = useI18n();
  const error = message.error;
  if (!error) return null;
  if (error.code === "rate_limited" || error.code === "spend_cap_reached") {
    return (
      <div className="flex items-center gap-2 rounded-card bg-sand p-3 text-[13px] text-cocoa" role="alert">
        <Clock size={16} aria-hidden="true" />
        {error.retry_after ? t("error.rateLimit.text", { seconds: error.retry_after }) : error.message}
      </div>
    );
  }
  const noRecords = error.code === "no_matching_records";
  const timeout = error.code === "llm_timeout" || error.code === "llm_unavailable";
  const title = noRecords ? t("error.noRecords.title") : timeout ? t("error.timeout.title") : t("error.generic.title");
  const text = noRecords ? t("error.noRecords.text") : timeout ? t("error.timeout.text") : error.message || t("error.generic.text");
  return (
    <div className={`rounded-card border border-line p-4 ${timeout ? "bg-brick-tint" : "bg-surface"}`} role="alert">
      <div className="flex items-start gap-3">
        <span className="mt-0.5 rounded-full bg-sand p-1.5 text-cocoa">
          <AlertCircle size={16} aria-hidden="true" />
        </span>
        <div className="space-y-1">
          <div className="text-[15px] font-semibold">{title}</div>
          <p className="text-[13px] text-slate">{text}</p>
          {noRecords ? (
            <Button className="mt-2" onClick={onClearFilters}>
              {t("error.noRecords.action")}
            </Button>
          ) : (
            <Button className="mt-2" onClick={onRetry}>
              <RotateCcw size={14} aria-hidden="true" /> {t("error.timeout.action")}
            </Button>
          )}
          {error.trace_id && <div className="font-mono text-[11px] text-muted">{t("error.trace", { id: error.trace_id })}</div>}
        </div>
      </div>
    </div>
  );
}

const REASONS = ["wrong_facts", "missing_information", "wrong_citation", "not_relevant", "wrong_language", "other"] as const;

function FeedbackBar({ message }: { message: ChatMessage }) {
  const { t } = useI18n();
  const [rating, setRating] = useState<"up" | "down" | null>(message.rating ?? null);
  const [reasons, setReasons] = useState<string[]>([]);
  const [sent, setSent] = useState(false);

  async function submit(next: "up" | "down", chosen: string[] = []) {
    setRating(next);
    setSent(false);
    try {
      await sendFeedback({ message_id: message.id, rating: next, reasons: chosen.length ? chosen : undefined });
      setSent(true);
    } catch {
      setSent(false);
    }
  }

  return (
    <div className="mt-2 flex flex-wrap items-center gap-2 text-[12px] text-muted">
      <span className="flex items-center gap-1">
        <Info size={12} aria-hidden="true" /> {t("answer.trust")}
      </span>
      <button type="button" aria-label={t("feedback.up")} aria-pressed={rating === "up"} className={`rounded-md p-1 hover:bg-sand ${rating === "up" ? "text-sage" : ""}`} onClick={() => submit("up")}>
        <ThumbsUp size={14} aria-hidden="true" />
      </button>
      <button type="button" aria-label={t("feedback.down")} aria-pressed={rating === "down"} className={`rounded-md p-1 hover:bg-sand ${rating === "down" ? "text-brick" : ""}`} onClick={() => {
          setRating("down");
          setSent(false); // the reasons form must show on every thumbs-down, even after a thumbs-up (FR-FB-01/02)
        }}>
        <ThumbsDown size={14} aria-hidden="true" />
      </button>
      {sent && <span>{t("feedback.thanks")}</span>}
      {rating === "down" && !sent && (
        <div className="flex w-full flex-wrap items-center gap-1.5">
          <span>{t("feedback.reasons")}</span>
          {REASONS.map((reason) => (
            <button
              key={reason}
              type="button"
              aria-pressed={reasons.includes(reason)}
              className={`rounded-full border px-2 py-0.5 ${reasons.includes(reason) ? "border-terracotta bg-terracotta-tint text-terracotta" : "border-line bg-surface"}`}
              onClick={() => setReasons((current) => (current.includes(reason) ? current.filter((r) => r !== reason) : [...current, reason]))}
            >
              {t(`feedback.reason.${reason}`)}
            </button>
          ))}
          <Button size="sm" onClick={() => submit("down", reasons)}>
            {t("feedback.submit")}
          </Button>
        </div>
      )}
    </div>
  );
}

export function AssistantMessage({
  message,
  activeN,
  onCite,
  onHover,
  onRetry,
  onClearFilters,
  onAsk,
}: {
  message: ChatMessage;
  activeN: number | null;
  onCite: (n: number) => void;
  onHover: (n: number | null) => void;
  onRetry: () => void;
  onClearFilters: () => void;
  onAsk: (question: string) => void;
}) {
  const { t } = useI18n();
  const filterLine = message.filters ? describeFilters(message.filters) : "";
  const scope = [
    filterLine ? t("chat.scope", { filters: filterLine }) : "",
    message.rewrittenQuestion ? t("chat.understoodAs", { text: message.rewrittenQuestion }) : "",
  ]
    .filter(Boolean)
    .join(" · ");
  const refusal = message.answerType === "refusal";
  const suggestions = message.sources?.no_sources?.suggestions ?? [];
  // the backend text starts with the same sentence as the heading; show it once
  const heading = t("refusal.heading");
  const refusalBody = message.text.startsWith(heading) ? message.text.slice(heading.length).trim() : message.text;

  return (
    <div className="flex gap-3">
      <Orb size={28} pulse={message.streaming && !message.text} />
      <div className="min-w-0 flex-1 space-y-2">
        {scope && (
          <div className="flex items-center gap-1 text-[12px] text-terracotta">
            <Info size={12} aria-hidden="true" /> {scope}
          </div>
        )}
        {message.streaming && !message.text && <div className="text-slate">{t("chat.typing")}</div>}
        {message.answerType === "small_talk" && (
          <span className="inline-flex items-center gap-1 rounded-full bg-sand px-2.5 py-0.5 text-[12px] text-cocoa">
            <Zap size={12} aria-hidden="true" /> {t("chat.smallTalk")}
          </span>
        )}
        {refusal ? (
          <div className="space-y-2">
            <h3 className="font-serif text-[24px] leading-7">{t("refusal.heading")}</h3>
            {refusalBody && <p className="text-slate">{refusalBody}</p>}
            {suggestions.length > 0 && (
              <div className="space-y-1.5">
                <div className="text-[13px] text-slate">{t("refusal.instead")}</div>
                <div className="flex flex-wrap gap-2">
                  {suggestions.map((s) => (
                    <Button key={s} variant="outline" size="pill" className="h-auto max-w-full whitespace-normal text-left" onClick={() => onAsk(s)}>
                      {s}
                    </Button>
                  ))}
                </div>
              </div>
            )}
            <p className="text-[12px] text-muted">{t("refusal.noCitations")}</p>
          </div>
        ) : (
          message.text && <AnswerText message={message} activeN={activeN} onCite={onCite} onHover={onHover} />
        )}
        {message.stopped && <span className="rounded-full bg-sand px-2 py-0.5 text-[12px] text-cocoa">{t("chat.stopped")}</span>}
        {message.error && <ErrorCard message={message} onRetry={onRetry} onClearFilters={onClearFilters} />}
        <div aria-live="polite" className="sr-only">
          {!message.streaming && message.text ? message.text : ""}
        </div>
        {!message.streaming && !message.error && message.answerType !== "small_talk" && message.text && <FeedbackBar message={message} />}
      </div>
    </div>
  );
}
