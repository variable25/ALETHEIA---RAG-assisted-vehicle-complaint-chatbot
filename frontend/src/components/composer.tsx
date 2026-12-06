"use client";

import { ArrowUp, Filter as FilterIcon, Square, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Command, CommandEmpty, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { getFilters } from "@/lib/api";
import { describeFilters } from "@/lib/citations";
import { useI18n } from "@/lib/i18n";
import type { Filters, FilterOptions } from "@/lib/types";

const MAX_CHARS = 1000;
const MAX_LINES = 6;

function FilterMenu({ filters, onChange }: { filters: Filters; onChange: (f: Filters) => void }) {
  const { t } = useI18n();
  const [options, setOptions] = useState<FilterOptions>({});
  const [changingMake, setChangingMake] = useState(false);
  useEffect(() => {
    getFilters(filters.make).then(setOptions).catch(() => setOptions({}));
  }, [filters.make]);
  const years = options.years?.map((y) => Number(y.value)).sort() ?? [2019, 2020, 2021, 2022, 2023, 2024, 2025];
  const label = (o: { label: string; count: number }) => `${o.label} (${o.count})`;
  const select = "mt-1 w-full rounded-lg border border-line bg-surface px-2 py-1.5 text-[13px] disabled:opacity-50";
  return (
    <div className="space-y-3">
      <div>
        <div className="text-[12px] font-medium text-slate">{t("filter.make")}</div>
        {filters.make && !changingMake ? (
          // A make is chosen: show it in one line instead of the whole list; "Change" opens the list again.
          <div className="mt-1 flex items-center justify-between rounded-lg border border-line bg-surface px-2 py-1.5 text-[13px]">
            <span className="font-semibold text-terracotta">
              {options.makes?.find((o) => o.value === filters.make)?.label ?? filters.make}
            </span>
            <button type="button" className="text-[12px] text-terracotta underline" onClick={() => setChangingMake(true)}>
              {t("filter.changeMake")}
            </button>
          </div>
        ) : (
          <Command className="mt-1 border border-line" label={t("filter.make")}>
            <CommandInput placeholder={t("filter.searchMake")} aria-label={t("filter.make")} />
            <CommandList>
              <CommandEmpty className="px-2 py-1 text-[12px] text-muted">{t("filter.noMatch")}</CommandEmpty>
              {options.makes?.map((o) => (
                <CommandItem
                  key={o.value}
                  value={o.label}
                  aria-selected={filters.make === o.value}
                  onSelect={() => {
                    setChangingMake(false);
                    onChange({ ...filters, make: filters.make === o.value ? undefined : o.value, model: undefined });
                  }}
                >
                  <span className={filters.make === o.value ? "font-semibold text-terracotta" : ""}>{o.label}</span>
                  <span className="text-[11px] text-muted">{o.count}</span>
                </CommandItem>
              ))}
            </CommandList>
          </Command>
        )}
      </div>
      <label className="block text-[12px] font-medium text-slate">
        {t("filter.model")}
        <select disabled={!filters.make} className={select} value={filters.model ?? ""} onChange={(e) => onChange({ ...filters, model: e.target.value || undefined })}>
          <option value="">{t("filter.any")}</option>
          {options.models?.map((o) => <option key={o.value} value={o.value}>{label(o)}</option>)}
        </select>
      </label>
      <div className="grid grid-cols-2 gap-2">
        {(["year_from", "year_to"] as const).map((key) => (
          <label key={key} className="block text-[12px] font-medium text-slate">
            {t(key === "year_from" ? "filter.yearFrom" : "filter.yearTo")}
            <select className={select} value={filters[key] ?? ""} onChange={(e) => onChange({ ...filters, [key]: e.target.value ? Number(e.target.value) : undefined })}>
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
      <Button variant="link" size="sm" className="!p-0 !text-[12px]" onClick={() => onChange({})}>
        {t("filter.clear")}
      </Button>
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
      <div
        data-testid="composer-box"
        className="rounded-composer border border-line bg-surface px-[18px] py-4 shadow-soft focus-within:outline focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-terracotta"
      >
        <textarea
          ref={area}
          rows={1}
          value={text}
          aria-label={t("chat.placeholder")}
          placeholder={t("chat.placeholder")}
          className="block w-full resize-none bg-transparent text-[15px] leading-[23px] placeholder:text-muted focus-visible:outline-none"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            }
          }}
        />
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <Popover>
            <PopoverTrigger asChild>
              <Button variant="outline" size="pill">
                <FilterIcon size={13} aria-hidden="true" /> {t("chat.filter")}
              </Button>
            </PopoverTrigger>
            <PopoverContent aria-label={t("filter.title")}>
              <FilterMenu filters={filters} onChange={onFiltersChange} />
            </PopoverContent>
          </Popover>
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
            <Button variant="oxblood" size="icon" aria-label={t("chat.stop")} onClick={onStop}>
              <Square size={13} fill="currentColor" aria-hidden="true" />
            </Button>
          ) : (
            <Button variant="oxblood" size="icon" aria-label={t("chat.send")} disabled={!canSend} onClick={submit}>
              <ArrowUp size={16} aria-hidden="true" />
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}
