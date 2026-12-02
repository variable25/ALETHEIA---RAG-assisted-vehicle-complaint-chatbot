"use client";

import { ArrowUp, Filter as FilterIcon, Square, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { getFilters } from "@/lib/api";
import { describeFilters } from "@/lib/citations";
import { useI18n } from "@/lib/i18n";
import type { Filters, FilterOptions } from "@/lib/types";

const MAX_CHARS = 1000;
const MAX_LINES = 6;

function FilterMenu({ filters, onChange, onClose }: { filters: Filters; onChange: (f: Filters) => void; onClose: () => void }) {
  const { t } = useI18n();
  const [options, setOptions] = useState<FilterOptions>({});
  useEffect(() => {
    getFilters(filters.make).then(setOptions).catch(() => setOptions({}));
  }, [filters.make]);
  const years = options.years?.map((y) => Number(y.value)).sort() ?? [2019, 2020, 2021, 2022, 2023, 2024, 2025];
  const label = (o: { label: string; count: number }) => `${o.label} (${o.count})`;
  return (
    <div role="dialog" aria-label={t("filter.title")} className="absolute bottom-full left-0 z-20 mb-2 w-[320px] space-y-3 rounded-card border border-line bg-surface p-4 shadow-soft"
      onKeyDown={(event) => event.key === "Escape" && onClose()}>
      <label className="block text-[12px] font-medium text-slate">
        {t("filter.make")}
        <select className="mt-1 w-full rounded-lg border border-line bg-surface px-2 py-1.5 text-[13px]" value={filters.make ?? ""}
          onChange={(e) => onChange({ ...filters, make: e.target.value || undefined, model: undefined })}>
          <option value="">{t("filter.any")}</option>
          {options.makes?.map((o) => <option key={o.value} value={o.value}>{label(o)}</option>)}
        </select>
      </label>
      <label className="block text-[12px] font-medium text-slate">
        {t("filter.model")}
        <select disabled={!filters.make} className="mt-1 w-full rounded-lg border border-line bg-surface px-2 py-1.5 text-[13px] disabled:opacity-50" value={filters.model ?? ""}
          onChange={(e) => onChange({ ...filters, model: e.target.value || undefined })}>
          <option value="">{t("filter.any")}</option>
          {options.models?.map((o) => <option key={o.value} value={o.value}>{label(o)}</option>)}
        </select>
      </label>
      <div className="grid grid-cols-2 gap-2">
        {(["year_from", "year_to"] as const).map((key) => (
          <label key={key} className="block text-[12px] font-medium text-slate">
            {t(key === "year_from" ? "filter.yearFrom" : "filter.yearTo")}
            <select className="mt-1 w-full rounded-lg border border-line bg-surface px-2 py-1.5 text-[13px]" value={filters[key] ?? ""}
              onChange={(e) => onChange({ ...filters, [key]: e.target.value ? Number(e.target.value) : undefined })}>
              <option value="">{t("filter.any")}</option>
              {years.map((y) => <option key={y} value={y}>{y}</option>)}
            </select>
          </label>
        ))}
      </div>
      <div>
        <div className="mb-1 text-[12px] font-medium text-slate">{t("filter.components")}</div>
        <div className="flex max-h-28 flex-wrap gap-1.5 overflow-y-auto">
          {options.components?.map((o) => {
            const on = filters.components?.includes(o.value) ?? false;
            return (
              <button key={o.value} type="button" aria-pressed={on}
                className={`rounded-full border px-2 py-0.5 text-[12px] ${on ? "border-terracotta bg-terracotta-tint text-terracotta" : "border-line bg-surface"}`}
                onClick={() => {
                  const current = filters.components ?? [];
                  const next = on ? current.filter((c) => c !== o.value) : [...current, o.value];
                  onChange({ ...filters, components: next.length ? next : undefined });
                }}>
                {label(o)}
              </button>
            );
          })}
        </div>
      </div>
      <button type="button" className="text-[12px] font-medium text-terracotta underline" onClick={() => onChange({})}>
        {t("filter.clear")}
      </button>
    </div>
  );
}

export function Composer({
  filters,
  onFiltersChange,
  streaming,
  onSend,
  onStop,
  wide,
}: {
  filters: Filters;
  onFiltersChange: (filters: Filters) => void;
  streaming: boolean;
  onSend: (question: string) => void;
  onStop: () => void;
  wide: boolean;
}) {
  const { t } = useI18n();
  const [text, setText] = useState("");
  const [menuOpen, setMenuOpen] = useState(false);
  const area = useRef<HTMLTextAreaElement>(null);

  // 1 line grows to 6 lines, then scrolls (FR-UI-02).
  useEffect(() => {
    const el = area.current;
    if (!el) return;
    el.style.height = "auto";
    const lineHeight = 23;
    el.style.height = `${Math.min(el.scrollHeight, lineHeight * MAX_LINES)}px`;
  }, [text]);

  const tooLong = text.length > MAX_CHARS;
  const canSend = text.trim().length > 0 && !tooLong && !streaming;
  const chips: { key: string; label: string; clear: () => void }[] = [];
  if (filters.make) chips.push({ key: "make", label: [filters.make, filters.model].filter(Boolean).join(" "), clear: () => onFiltersChange({ ...filters, make: undefined, model: undefined }) });
  if (filters.year_from || filters.year_to) chips.push({ key: "years", label: describeFilters({ year_from: filters.year_from, year_to: filters.year_to }), clear: () => onFiltersChange({ ...filters, year_from: undefined, year_to: undefined }) });
  if (filters.components?.length) chips.push({ key: "components", label: filters.components.join(", "), clear: () => onFiltersChange({ ...filters, components: undefined }) });

  function submit() {
    if (!canSend) return;
    onSend(text.trim());
    setText("");
  }

  return (
    <div className={`relative mx-auto w-full ${wide ? "max-w-[820px]" : "max-w-[660px]"}`}>
      <div className="rounded-composer border border-line bg-surface px-[18px] py-4 shadow-soft">
        <textarea
          ref={area}
          rows={1}
          value={text}
          aria-label={t("chat.placeholder")}
          placeholder={t("chat.placeholder")}
          className="block w-full resize-none bg-transparent text-[15px] leading-[23px] outline-none placeholder:text-muted"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button type="button" className="btn-outline" aria-expanded={menuOpen} onClick={() => setMenuOpen(!menuOpen)}>
            <FilterIcon size={13} aria-hidden="true" /> {t("chat.filter")}
          </button>
          {chips.map((chip) => (
            <span key={chip.key} className="inline-flex items-center gap-1 rounded-full bg-sand px-2.5 py-1 text-[12px] text-cocoa">
              {chip.label}
              <button type="button" aria-label={`${t("filter.clear")}: ${chip.label}`} onClick={chip.clear}>
                <X size={12} aria-hidden="true" />
              </button>
            </span>
          ))}
          <span className="flex-1" />
          {text.length >= 800 && (
            <span className={`text-[12px] ${tooLong ? "text-brick" : "text-muted"}`}>{t("chat.counter", { n: text.length })}</span>
          )}
          {streaming ? (
            <button type="button" aria-label={t("chat.stop")} className="flex h-[34px] w-[34px] items-center justify-center rounded-full bg-oxblood text-surface" onClick={onStop}>
              <Square size={13} fill="currentColor" aria-hidden="true" />
            </button>
          ) : (
            <button type="button" aria-label={t("chat.send")} disabled={!canSend} className="flex h-[34px] w-[34px] items-center justify-center rounded-full bg-oxblood text-surface disabled:opacity-40" onClick={submit}>
              <ArrowUp size={16} aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
      {menuOpen && <FilterMenu filters={filters} onChange={onFiltersChange} onClose={() => setMenuOpen(false)} />}
    </div>
  );
}
