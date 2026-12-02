"use client";

import { PanelRight, Plus, Trash2 } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Composer } from "@/components/composer";
import { AssistantMessage, UserBubble } from "@/components/messages";
import { SourcesPanel } from "@/components/sources";
import { Orb, formatDate } from "@/components/ui";
import {
  deleteConversation,
  getConversation,
  getFilters,
  listConversations,
  streamChat,
  type ConversationDetail,
} from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { ChatMessage, ConversationSummary, Filters, SourceCard } from "@/lib/types";

const newId = () => (typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID() : String(Date.now() + Math.random()));

function fromServer(detail: ConversationDetail): ChatMessage[] {
  return detail.messages.map((m) => ({
    id: m.id,
    role: m.role,
    text: m.text,
    answerType: m.answer_type,
    language: m.language,
    rewrittenQuestion: m.rewritten_question,
    filters: m.filters,
    citations: m.citations,
    sources: m.sources ? { cited: m.sources, also_retrieved: [] } : undefined,
    rating: m.rating,
    traceId: m.trace_id,
  }));
}

export default function ChatPage() {
  const { t, language, setLanguage } = useI18n();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [conversationId, setConversationId] = useState<string | undefined>();
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [filters, setFilters] = useState<Filters>({});
  const [streaming, setStreaming] = useState(false);
  const [panelFor, setPanelFor] = useState<string | null>(null); // message whose sources the panel shows
  const [panelOpen, setPanelOpen] = useState(false);
  const [openCard, setOpenCard] = useState<SourceCard | null>(null);
  const [activeN, setActiveN] = useState<number | null>(null);
  const [coverage, setCoverage] = useState<string>("");
  const abort = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const lastQuestion = useRef<string>("");

  const refreshConversations = useCallback(() => {
    listConversations().then(setConversations).catch(() => undefined);
  }, []);

  useEffect(() => {
    refreshConversations();
    getFilters()
      .then((f) => {
        const date = f.coverage?.last_loaded_at ? formatDate(f.coverage.last_loaded_at, language) : "";
        setCoverage(date ? t("footer.coverage", { date }) : t("footer.coverageNoDate"));
      })
      .catch(() => setCoverage(t("footer.coverageNoDate")));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [language]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  const panelMessage = messages.find((m) => m.id === panelFor);
  const panelSources = panelMessage?.sources;
  const sourceCount = panelSources?.cited.length ?? 0;
  const canShowPanel = Boolean(panelSources) && panelMessage?.answerType !== "small_talk" && !panelMessage?.error;

  const patch = useCallback((id: string, change: Partial<ChatMessage> | ((m: ChatMessage) => Partial<ChatMessage>)) => {
    setMessages((current) =>
      current.map((m) => (m.id === id ? { ...m, ...(typeof change === "function" ? change(m) : change) } : m)),
    );
  }, []);

  const send = useCallback(
    async (question: string) => {
      lastQuestion.current = question;
      const userId = newId();
      let assistantId = newId();
      setMessages((current) => [
        ...current,
        { id: userId, role: "user", text: question },
        { id: assistantId, role: "assistant", text: "", streaming: true },
      ]);
      setStreaming(true);
      setOpenCard(null);
      const controller = new AbortController();
      abort.current = controller;
      try {
        for await (const event of streamChat({ question, conversationId, filters, uiLanguage: language, signal: controller.signal })) {
          if (event.event === "meta") {
            const previous = assistantId;
            assistantId = event.data.message_id;
            setConversationId(event.data.conversation_id);
            patch(previous, { id: assistantId, traceId: event.data.trace_id, language: event.data.answer_language, rewrittenQuestion: event.data.rewritten_question, filters: event.data.filters });
          } else if (event.event === "token") {
            patch(assistantId, (m) => ({ text: m.text + event.data.text }));
          } else if (event.event === "sources") {
            patch(assistantId, { sources: event.data });
            // Panel rules (D-15): opens for cited answers and for refusals; small talk and errors keep it hidden.
            const isRefusal = event.data.cited.length === 0 && Boolean(event.data.no_sources);
            if (event.data.cited.length > 0 || isRefusal) {
              setPanelFor(assistantId);
              setPanelOpen(true);
            }
          } else if (event.event === "done") {
            patch(assistantId, { streaming: false, answerType: event.data.answer_type, citations: event.data.citations });
            if (event.data.answer_type === "small_talk") setPanelOpen(false);
          } else if (event.event === "error") {
            patch(assistantId, { streaming: false, answerType: "error", error: event.data, text: "" });
            setPanelOpen(false);
          }
        }
      } catch (error) {
        if ((error as Error).name === "AbortError") {
          patch(assistantId, { streaming: false, stopped: true });
        } else {
          patch(assistantId, { streaming: false, answerType: "error", error: { code: "service_unavailable", message: t("error.generic.text") } });
        }
      } finally {
        patch(assistantId, { streaming: false });
        setStreaming(false);
        abort.current = null;
        refreshConversations();
      }
    },
    [conversationId, filters, language, patch, refreshConversations, t],
  );

  function startNew() {
    abort.current?.abort();
    setMessages([]);
    setConversationId(undefined);
    setPanelOpen(false);
    setPanelFor(null);
    setOpenCard(null);
  }

  async function openConversation(id: string) {
    abort.current?.abort();
    const detail = await getConversation(id);
    const loaded = fromServer(detail);
    setMessages(loaded);
    setConversationId(id);
    setOpenCard(null);
    const last = [...loaded].reverse().find((m) => m.role === "assistant" && m.sources);
    setPanelFor(last?.id ?? null);
    setPanelOpen(false);
  }

  const onCite = useCallback(
    (messageId: string, n: number) => {
      const message = messages.find((m) => m.id === messageId);
      const card = message?.sources?.cited.find((c) => c.n === n);
      setPanelFor(messageId);
      setPanelOpen(true);
      setOpenCard(card ?? null);
      setActiveN(n);
    },
    [messages],
  );

  const empty = messages.length === 0;
  const showPanel = panelOpen && canShowPanel;
  const greeting = useMemo(() => t("empty.greeting"), [t]);

  return (
    <div className="flex h-screen overflow-hidden bg-canvas">
      <nav aria-label={t("brand")} className="hidden w-[264px] shrink-0 flex-col gap-4 bg-sand px-4 py-5 md:flex">
        <div className="flex items-center gap-2">
          <Orb size={26} />
          <span className="font-serif text-[22px]">{t("brand")}</span>
        </div>
        <button type="button" className="btn-ink w-full !rounded-xl" onClick={startNew}>
          <Plus size={15} aria-hidden="true" /> {t("chat.newConversation")}
        </button>
        <div className="overline">{t("chat.recent")}</div>
        <ul className="flex-1 space-y-1 overflow-y-auto">
          {conversations.length === 0 && <li className="text-[13px] text-muted">{t("chat.noConversations")}</li>}
          {conversations.map((c) => (
            <li key={c.id} className={`group flex items-center rounded-xl ${c.id === conversationId ? "bg-surface" : "hover:bg-canvas"}`}>
              <button type="button" className="flex-1 truncate px-3 py-2 text-left text-[13px]" onClick={() => openConversation(c.id)}>
                {c.title}
              </button>
              <button
                type="button"
                aria-label={t("chat.deleteConversation")}
                className="mr-2 hidden rounded p-1 text-muted hover:text-brick group-hover:block"
                onClick={async () => {
                  await deleteConversation(c.id);
                  if (c.id === conversationId) startNew();
                  refreshConversations();
                }}
              >
                <Trash2 size={13} aria-hidden="true" />
              </button>
            </li>
          ))}
        </ul>
        <div className="flex items-center justify-between text-[12px] text-cocoa">
          <button type="button" className="underline" onClick={() => setLanguage(language === "en" ? "de" : "en")}>
            {language === "en" ? "Deutsch" : "English"}
          </button>
          <span className="flex gap-3">
            <Link href="/privacy" className="underline">{t("privacy.title")}</Link>
            <Link href="/admin" className="underline">{t("admin.title")}</Link>
          </span>
        </div>
      </nav>

      <main className="flex min-w-0 flex-1 flex-col gap-4 px-10 py-[18px]">
        <header className="flex h-9 items-center justify-between">
          <h1 className="truncate text-[14px] font-semibold text-cocoa">
            {conversations.find((c) => c.id === conversationId)?.title ?? ""}
          </h1>
          {canShowPanel && (
            <button type="button" className="btn-outline" aria-pressed={showPanel} onClick={() => setPanelOpen(!panelOpen)}>
              <PanelRight size={14} aria-hidden="true" /> {t("chat.sourcesToggle", { n: sourceCount })}
            </button>
          )}
        </header>

        <section className="flex-1 overflow-y-auto" aria-label="Conversation">
          {empty ? (
            <div className="mx-auto flex h-full max-w-[760px] flex-col items-center justify-center gap-6 text-center">
              <Orb size={112} />
              <h2 className="font-serif text-[44px] leading-[52px]">{greeting}</h2>
              <div className="flex flex-wrap justify-center gap-2">
                {["empty.suggestion1", "empty.suggestion2", "empty.suggestion3"].map((key) => (
                  <button key={key} type="button" className="btn-outline" onClick={() => send(t(key))}>
                    {t(key)}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-[760px] space-y-5 pb-4">
              {messages.map((m) =>
                m.role === "user" ? (
                  <UserBubble key={m.id} text={m.text} />
                ) : (
                  <AssistantMessage
                    key={m.id}
                    message={m}
                    activeN={panelFor === m.id ? activeN : null}
                    onCite={(n) => onCite(m.id, n)}
                    onHover={setActiveN}
                    onRetry={() => send(lastQuestion.current)}
                    onClearFilters={() => setFilters({})}
                    onAsk={send}
                  />
                ),
              )}
              <div ref={bottom} />
            </div>
          )}
        </section>

        <Composer filters={filters} onFiltersChange={setFilters} streaming={streaming} onSend={send} onStop={() => abort.current?.abort()} wide={!showPanel} />
        <footer className="text-center text-[12px] text-muted">{coverage}</footer>
      </main>

      {showPanel && panelSources && (
        <div className="fixed inset-y-0 right-0 z-30 w-full max-w-[432px] shadow-soft xl:static xl:z-auto xl:w-[432px] xl:max-w-none xl:shrink-0 xl:shadow-none">
          <SourcesPanel
            sources={panelSources}
            activeN={activeN}
            onHover={setActiveN}
            onClose={() => setPanelOpen(false)}
            openCard={openCard}
            onOpenCard={setOpenCard}
            onBack={() => setOpenCard(null)}
            onAsk={send}
          />
        </div>
      )}
    </div>
  );
}
