"use client";

import { ArrowLeft, ExternalLink, Search, X } from "lucide-react";
import { type RefObject, useEffect, useRef, useState } from "react";
import { getRecord } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { RecordView as RecordData, SourceCard as Card, SourcesEvent } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { Collapsible, formatDate, TypeBadge } from "./common";

export function CitationChip({
  n,
  title,
  active,
  onActivate,
  onHover,
}: {
  n: number;
  title: string;
  active: boolean;
  onActivate: (n: number) => void;
  onHover: (n: number | null) => void;
}) {
  const { t } = useI18n();
  return (
    <Tooltip>
      <TooltipTrigger asChild>
    <button
      type="button"
      aria-label={t("sources.citationLabel", { n, title })}
      className={`mx-0.5 inline-flex h-[20px] min-w-[22px] items-center justify-center rounded-md px-1.5 align-baseline text-[12px] font-semibold ${
        active ? "bg-terracotta text-surface" : "bg-terracotta-tint text-terracotta hover:bg-terracotta hover:text-surface"
      }`}
      onClick={() => onActivate(n)}
      onMouseEnter={() => onHover(n)}
      onMouseLeave={() => onHover(null)}
      onFocus={() => onHover(n)}
      onBlur={() => onHover(null)}
    >
      {n}
    </button>
      </TooltipTrigger>
      {title && <TooltipContent>{title}</TooltipContent>}
    </Tooltip>
  );
}

export function SourceCardView({
  card,
  active,
  onOpen,
  onHover,
}: {
  card: Card;
  active?: boolean;
  onOpen: (card: Card) => void;
  onHover?: (n: number | null) => void;
}) {
  const { t, language } = useI18n();
  return (
    <button
      type="button"
      data-source-n={card.n}
      onClick={() => onOpen(card)}
      onMouseEnter={() => onHover?.(card.n ?? null)}
      onMouseLeave={() => onHover?.(null)}
      className={`block w-full rounded-card border p-4 text-left ${
        active ? "border-terracotta bg-terracotta-tint" : "border-line bg-surface hover:border-terracotta"
      }`}
    >
      <div className="mb-2 flex flex-wrap items-center gap-2">
        {card.n !== undefined && (
          <span className="rounded-md bg-terracotta-tint px-1.5 text-[12px] font-semibold text-terracotta">{card.n}</span>
        )}
        <TypeBadge type={card.type} label={t(card.type === "recall" ? "sources.recall" : "sources.complaint")} />
        <span className="font-mono text-[12px] text-cocoa">{card.source_id}</span>
      </div>
      <div className="text-[15px] font-semibold">{card.vehicle_summary || card.title}</div>
      <div className="mt-1 text-[12px] text-slate">
        {[card.components.join(", "), formatDate(card.date, language)].filter(Boolean).join(" · ")}
      </div>
      <p className="mt-2 text-[13px] text-slate">“{card.excerpt}”</p>
    </button>
  );
}

/** The cited passage of the record text, without sentences whose phone number or e-mail was removed. */
function citedPassage(text: string, offsets: [number, number] | undefined): string {
  if (!offsets || offsets[1] <= offsets[0] || offsets[1] > text.length) return "";
  const passage = text.slice(offsets[0], offsets[1]);
  return passage.replace(/[^.!?\n]*\[removed\][^.!?\n]*[.!?]?/g, "").replace(/[ \t]{2,}/g, " ").trim();
}

export function RecordBody({ record, offsets, citedN }: { record: RecordData; offsets?: [number, number]; citedN?: number }) {
  const { t, language } = useI18n();
  const markRef = useRef<HTMLElement>(null);
  const mark = citedPassage(record.body_text, offsets);
  // the highlighted passage scrolls into view when the record opens (design-spec 3.4)
  useEffect(() => {
    markRef.current?.scrollIntoView?.({ block: "center" });
  }, [record.id, offsets?.[0], offsets?.[1]]);
  const meta: [string, string][] = [
    [t("sources.title"), record.provenance.source],
    [t("record.vehicles"), record.vehicles.map((v) => `${v.make} ${v.model} ${v.model_year}`).join(", ")],
    [t("record.components"), record.components.map((c) => c.component).join(", ")],
  ];
  if (record.recall?.report_date) meta.push([t("record.reportDate"), formatDate(record.recall.report_date, language)]);
  if (record.recall?.manufacturer) meta.push([t("record.manufacturer"), record.recall.manufacturer]);
  if (record.recall?.potentially_affected) meta.push([t("record.affected"), String(record.recall.potentially_affected)]);
  if (record.complaint?.complaint_date) meta.push([t("record.complaintDate"), formatDate(record.complaint.complaint_date, language)]);
  return (
    <article className="space-y-4">
      <div className="flex items-center gap-2">
        <TypeBadge type={record.type} label={t(record.type === "recall" ? "sources.recall" : "sources.complaint")} />
        <span className="font-mono text-[20px] text-cocoa">{record.source_id}</span>
      </div>
      <h2 className="font-serif text-[26px] leading-8">{record.title}</h2>
      <dl className="grid grid-cols-[110px_1fr] gap-x-3 gap-y-1 rounded-answer bg-canvas p-3 text-[12px]">
        {meta.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-slate">{label}</dt>
            <dd className="font-medium">{value}</dd>
          </div>
        ))}
      </dl>
      {citedN !== undefined && <p className="text-[12px] text-terracotta">{t("sources.citedAs", { n: citedN })}</p>}
      {/* The cited passage is highlighted where it stands in the text, not repeated in a block of its own. */}
      {record.recall?.defect_summary && <Section title={t("sources.defect")} text={record.recall.defect_summary} mark={mark} markRef={markRef} />}
      {record.recall?.consequence && <Section title={t("sources.consequence")} text={record.recall.consequence} mark={mark} markRef={markRef} />}
      {record.recall?.remedy && <Section title={t("sources.remedy")} text={record.recall.remedy} mark={mark} markRef={markRef} />}
      {record.complaint?.narrative && <Section title={t("record.narrative")} text={record.complaint.narrative} mark={mark} markRef={markRef} />}
      <p className="text-[12px] text-muted">
        {t("sources.provenance", {
          file: record.provenance.source_file ?? "NHTSA",
          date: formatDate(record.provenance.retrieved_at, language),
        })}
      </p>
      {record.nhtsa_url && (
        <a className="inline-flex items-center gap-1 text-[13px] font-medium text-terracotta underline" href={record.nhtsa_url} target="_blank" rel="noreferrer">
          {t("sources.openNhtsa")} <ExternalLink size={13} aria-hidden="true" />
        </a>
      )}
    </article>
  );
}

function Section({ title, text, mark, markRef }: { title: string; text: string; mark?: string; markRef?: RefObject<HTMLElement | null> }) {
  // Highlight only a part of the section: a passage that is the whole record (a recall) is not marked.
  const at = mark && mark.length < text.length ? text.indexOf(mark) : -1;
  return (
    <section>
      <div className="overline mb-1">{title}</div>
      <p className="whitespace-pre-wrap text-[13px] leading-[19px]">
        {at < 0 || !mark ? (
          text
        ) : (
          <>
            {text.slice(0, at)}
            <mark ref={markRef} className="rounded-sm bg-terracotta-tint px-0.5 font-semibold text-ink">{mark}</mark>
            {text.slice(at + mark.length)}
          </>
        )}
      </p>
    </section>
  );
}

/** Fetches a record and shows it (panel record view and the /records/[id] page). */
export function RecordLoader({ id, offsets, citedN }: { id: string; offsets?: [number, number]; citedN?: number }) {
  const { t } = useI18n();
  const [record, setRecord] = useState<RecordData | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let cancelled = false;
    setRecord(null);
    setFailed(false);
    getRecord(id)
      .then((data) => !cancelled && setRecord(data))
      .catch(() => !cancelled && setFailed(true));
    return () => {
      cancelled = true;
    };
  }, [id]);
  if (failed) return <p className="text-slate">{t("record.notFound")}</p>;
  if (!record) return <p className="text-slate">{t("common.loading")}</p>;
  return <RecordBody record={record} offsets={offsets} citedN={citedN} />;
}

export function SourcesPanel({
  sources,
  activeN,
  onHover,
  onClose,
  openCard,
  onOpenCard,
  onBack,
  onAsk,
}: {
  sources: SourcesEvent;
  activeN: number | null;
  onHover: (n: number | null) => void;
  onClose: () => void;
  openCard: Card | null;
  onOpenCard: (card: Card) => void;
  onBack: () => void;
  onAsk?: (question: string) => void;
}) {
  const { t, language } = useI18n();
  const none = sources.no_sources;
  const refusal = sources.cited.length === 0;
  return (
    <aside
      aria-label={t("sources.title")}
      className="flex h-full w-full flex-col gap-3.5 overflow-y-auto border-l border-line bg-surface px-5 py-[18px]"
    >
      <div className="flex items-center justify-between">
        {openCard ? (
          <button type="button" onClick={onBack} className="inline-flex items-center gap-1 text-[13px] font-medium text-terracotta">
            <ArrowLeft size={14} aria-hidden="true" /> {t("sources.allSources")}
          </button>
        ) : (
          <h2 className="font-serif text-[22px] leading-7">{t("sources.title")}</h2>
        )}
        <Button variant="ghost" size="sm" aria-label={t("sources.close")} onClick={onClose} className="!p-1">
          <X size={16} aria-hidden="true" />
        </Button>
      </div>

      {openCard ? (
        <RecordLoader id={openCard.record_id} offsets={openCard.offsets} citedN={openCard.n} />
      ) : refusal ? (
        <div className="rounded-[18px] bg-canvas p-4">
          <Search size={20} className="mb-2 text-slate" aria-hidden="true" />
          <h3 className="font-serif text-[22px]">{t("sources.none")}</h3>
          <p className="mt-1 text-[13px] text-slate">{t("sources.noneText")}</p>
          {none && (
            <dl className="mt-3 space-y-1 text-[12px]">
              {none.records_searched !== undefined && <Row label={t("sources.searched")} value={none.records_searched.toLocaleString(language === "de" ? "de-DE" : "en-GB")} />}
              {none.best_score !== undefined && (
                <Row label={t("sources.bestScore")} value={`${none.best_score.toFixed(2)} / ${(none.threshold ?? 0).toFixed(2)}`} mono />
              )}
              {none.llm_called === false && <Row label={t("sources.llmSkipped")} value="✓" />}
            </dl>
          )}
          {none?.suggestions && none.suggestions.length > 0 && onAsk && (
            <div className="mt-3 flex flex-wrap gap-2">
              {none.suggestions.map((s) => (
                <Button key={s} variant="outline" size="pill" className="h-auto max-w-full whitespace-normal text-left" onClick={() => onAsk(s)}>
                  {s}
                </Button>
              ))}
            </div>
          )}
          {none?.nearest && none.nearest.length > 0 && (
            <div className="mt-3">
              <Collapsible title={t("sources.nearest", { n: none.nearest.length })}>
                {none.nearest.map((card) => (
                  <SourceCardView key={card.record_id} card={card} onOpen={onOpenCard} />
                ))}
              </Collapsible>
            </div>
          )}
        </div>
      ) : (
        <>
          <div className="overline">{t("sources.cited")}</div>
          <div className="space-y-2.5">
            {sources.cited.map((card) => (
              <SourceCardView key={`${card.record_id}-${card.n}`} card={card} active={activeN === card.n} onOpen={onOpenCard} onHover={onHover} />
            ))}
          </div>
          {sources.also_retrieved.length > 0 && (
            <Collapsible title={t("sources.also", { n: sources.also_retrieved.length })}>
              {sources.also_retrieved.map((card) => (
                <SourceCardView key={card.record_id} card={card} onOpen={onOpenCard} />
              ))}
            </Collapsible>
          )}
        </>
      )}
    </aside>
  );
}

function Row({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex justify-between gap-3">
      <dt className="text-slate">{label}</dt>
      <dd className={`font-medium ${mono ? "font-mono" : ""}`}>{value}</dd>
    </div>
  );
}
