"use client";

import { Check } from "lucide-react";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Bars, Donut, Sparkline } from "@/components/charts";
import { Pill, formatDate } from "@/components/common";
import { ApiRequestError, cancelIngestionRun, listIngestionRuns, startIngestionRun } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { IngestionRun, IngestionStage } from "@/lib/types";

const STAGES = ["download", "parse", "normalise", "chunk", "embed", "index"] as const;
const POLL_MS = 2000; // A-1: the admin page polls every 2 s while a run is active.

function statusTone(status: IngestionRun["status"]): "sage" | "ochre" | "brick" | "sand" {
  if (status === "success") return "sage";
  if (status === "partial" || status === "running") return "ochre";
  if (status === "failed") return "brick";
  return "sand";
}

const number = (value: number | undefined, language: string) =>
  (value ?? 0).toLocaleString(language === "de" ? "de-DE" : "en-GB");

function Stepper({ run }: { run: IngestionRun }) {
  const { t } = useI18n();
  const byName = new Map<string, IngestionStage>((run.stages ?? []).map((s) => [s.name, s]));
  return (
    <ol className="grid grid-cols-6 gap-2" aria-label={t("ingestion.title")}>
      {STAGES.map((name) => {
        const stage = byName.get(name);
        const state = stage?.state ?? "waiting";
        const dot =
          state === "done" ? "bg-sage text-surface" : state === "running" ? "bg-terracotta text-surface" : state === "failed" ? "bg-brick text-surface" : "bg-sand text-muted";
        return (
          <li key={name} className="space-y-1.5" aria-current={state === "running" ? "step" : undefined}>
            <div className="flex items-center gap-2">
              <span className={`flex h-5 w-5 items-center justify-center rounded-full text-[11px] ${dot}`}>
                {state === "done" ? <Check size={12} aria-hidden="true" /> : ""}
              </span>
              <span className="text-[13px] font-medium">{t(`ingestion.stage.${name}`)}</span>
            </div>
            <div className="h-2 rounded-full bg-sand" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round((stage?.progress ?? 0) * 100)} aria-label={t(`ingestion.stage.${name}`)}>
              <div className="h-2 rounded-full bg-terracotta" style={{ width: `${Math.round((stage?.progress ?? 0) * 100)}%` }} />
            </div>
            <div className="truncate text-[11px] text-muted">{stage?.detail ?? ""}</div>
          </li>
        );
      })}
    </ol>
  );
}

function Kpi({ label, value }: { label: string; value: string }) {
  return (
    <div className="tile">
      <div className="text-[14px] font-semibold">{label}</div>
      <div className="mt-2 font-serif text-[32px] leading-9">{value}</div>
    </div>
  );
}

export default function IngestionPage() {
  const { t, language } = useI18n();
  const router = useRouter();
  const [runs, setRuns] = useState<IngestionRun[] | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [cancelAsked, setCancelAsked] = useState(false);

  const load = useCallback(async () => {
    try {
      setRuns(await listIngestionRuns());
    } catch (error) {
      if (error instanceof ApiRequestError && error.status === 401) router.push("/login");
    }
  }, [router]);

  useEffect(() => {
    load();
  }, [load]);

  const current = runs?.[0];
  const running = current?.status === "running";

  useEffect(() => {
    if (!running) return;
    const timer = setInterval(load, POLL_MS);
    return () => clearInterval(timer);
  }, [running, load]);

  useEffect(() => {
    if (!running) setCancelAsked(false);
  }, [running]);

  async function start() {
    setMessage(null);
    try {
      await startIngestionRun({ makes: "all_light_vehicles", year_from: 2019, year_to: 2025 });
      await load();
    } catch (error) {
      if (error instanceof ApiRequestError && error.status === 409) setMessage(t("ingestion.runInProgress"));
      else setMessage(t("error.generic.text"));
    }
  }

  async function cancel() {
    if (!current) return;
    setCancelAsked(true);
    try {
      await cancelIngestionRun(current.id);
    } catch {
      setCancelAsked(false);
    }
  }

  const counts = current?.counts;
  const scope = current?.scope;
  const scopeText =
    scope?.makes && scope.makes !== "all_light" && scope.makes !== "all_light_vehicles"
      ? (Array.isArray(scope.makes) ? scope.makes.join(", ") : String(scope.makes))
      : t("ingestion.allLight");
  const attention: string[] = [];
  if (current?.unmapped_components?.length) attention.push(t("ingestion.unmapped", { list: current.unmapped_components.join(", ") }));
  if (current?.error) attention.push(current.error);
  if ((counts?.rejected ?? 0) > 0) attention.push(`${t("ingestion.kpi.rejected")}: ${number(counts?.rejected, language)}`);

  return (
    <div className="space-y-4">
      <header className="flex items-start justify-between gap-4">
        <div>
          <h1 className="font-serif text-[34px] leading-10">{t("ingestion.title")}</h1>
          <p className="text-slate">{t("ingestion.subtitle")}</p>
        </div>
        {running ? (
          <Button variant="outline" size="pill" disabled={cancelAsked} onClick={cancel}>
            {t("ingestion.cancel")}
          </Button>
        ) : (
          <Button variant="oxblood" onClick={start}>
            {t("ingestion.start")}
          </Button>
        )}
      </header>

      {message && (
        <div role="alert" className="rounded-xl bg-ochre-tint px-3 py-2 text-[13px] text-ochre">
          {message}
        </div>
      )}
      {cancelAsked && running && (
        <div role="status" className="rounded-xl bg-sand px-3 py-2 text-[13px] text-cocoa">
          {t("ingestion.cancelRequested")}
        </div>
      )}

      {runs === null ? (
        <p className="text-slate">{t("common.loading")}</p>
      ) : !current ? (
        <p className="text-slate">{t("ingestion.noRuns")}</p>
      ) : (
        <>
          <section className="tile space-y-4" aria-label={t("ingestion.title")}>
            <div className="flex flex-wrap items-center gap-3">
              <Pill tone={statusTone(current.status)}>{t(`ingestion.status.${current.status}`)}</Pill>
              <span className="text-[13px] text-slate">
                {scopeText} · {t("ingestion.years", { from: scope?.year_from ?? 2019, to: scope?.year_to ?? 2025 })}
              </span>
              <span className="text-[13px] text-muted">{formatDate(current.started_at, language)}</span>
            </div>
            <Stepper run={current} />
          </section>

          <section className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Kpi label={t("ingestion.kpi.read")} value={number(counts?.read, language)} />
            <Kpi label={t("ingestion.kpi.inserted")} value={number(counts?.inserted, language)} />
            <Kpi label={t("ingestion.kpi.updated")} value={number(counts?.updated, language)} />
            <Kpi label={t("ingestion.kpi.unchanged")} value={number(counts?.unchanged, language)} />
            <Kpi label={t("ingestion.kpi.chunks")} value={number(counts?.chunks, language)} />
            <Kpi label={t("ingestion.kpi.embeddings")} value={number(counts?.embeddings, language)} />
            <Kpi label={t("ingestion.kpi.tokens")} value={number(current.tokens, language)} />
            <Kpi label={t("ingestion.kpi.cost")} value={`€${(current.cost_eur ?? 0).toFixed(2)}`} />
          </section>

          <section className="grid gap-3 md:grid-cols-2">
            <div className="tile">
              <h2 className="mb-2 text-[14px] font-semibold">{t("ingestion.outcome")}</h2>
              <Donut
                caption={t("ingestion.kpi.read")}
                centre={number(counts?.read, language)}
                data={[
                  { label: t("ingestion.kpi.inserted"), value: counts?.inserted ?? 0 },
                  { label: t("ingestion.kpi.updated"), value: counts?.updated ?? 0 },
                  { label: t("ingestion.kpi.unchanged"), value: counts?.unchanged ?? 0 },
                  { label: t("ingestion.kpi.rejected"), value: counts?.rejected ?? 0 },
                ]}
              />
            </div>
            <div className="tile">
              <h2 className="mb-2 text-[14px] font-semibold">{t("ingestion.stageTime")}</h2>
              <Bars
                data={(current.stages ?? []).filter((s) => s.seconds !== undefined).map((s) => ({ label: t(`ingestion.stage.${s.name}`), value: s.seconds ?? 0 }))}
                format={(v) => `${v.toFixed(0)} s`}
              />
              <div className="mt-3 flex items-center gap-3 text-[12px] text-slate">
                {t("ingestion.trend")}
                <Sparkline label={t("ingestion.trend")} values={[...runs].reverse().map((r) => r.counts?.read ?? 0)} />
              </div>
            </div>
          </section>

          {attention.length > 0 && (
            <section className="tile" aria-label={t("ingestion.attention")}>
              <h2 className="mb-2 text-[14px] font-semibold">{t("ingestion.attention")}</h2>
              <ul className="space-y-1 text-[13px] text-slate">
                {attention.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </section>
          )}

          <section className="tile" aria-label={t("ingestion.pastRuns")}>
            <h2 className="mb-2 text-[14px] font-semibold">{t("ingestion.pastRuns")}</h2>
            <table className="w-full text-left text-[12px]">
              <thead>
                <tr className="bg-canvas text-[11px] font-semibold text-slate">
                  <th className="rounded-l-[10px] px-3 py-2">{t("table.start")}</th>
                  <th className="px-3 py-2">{t("ingestion.kpi.read")}</th>
                  <th className="px-3 py-2">{t("ingestion.kpi.embeddings")}</th>
                  <th className="rounded-r-[10px] px-3 py-2">{t("table.status")}</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.id} className={run.id === current.id ? "bg-terracotta-tint" : ""}>
                    <td className="px-3 py-2">{formatDate(run.started_at, language)}</td>
                    <td className="px-3 py-2">{number(run.counts?.read, language)}</td>
                    <td className="px-3 py-2">{number(run.counts?.embeddings, language)}</td>
                    <td className="px-3 py-2">
                      <Pill tone={statusTone(run.status)}>{t(`ingestion.status.${run.status}`)}</Pill>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  );
}
