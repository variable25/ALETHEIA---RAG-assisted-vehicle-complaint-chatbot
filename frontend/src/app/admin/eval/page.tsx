"use client";

import { useState } from "react";
import { Bars, Donut, Gauge, Trend } from "@/components/charts";
import { Pill, formatDate } from "@/components/common";
import { Card } from "@/components/ui/card";
import { listEvalRuns } from "@/lib/api";
import { gateChecks, gatePassCount, metricDeltas } from "@/lib/eval";
import { useI18n } from "@/lib/i18n";
import { useAdminData } from "@/lib/use-admin-data";
import type { EvalRun } from "@/lib/types";

const pct = (v: number | undefined) => (v === undefined ? "–" : v.toFixed(2));

/** Eval dashboard (FR-EVAL-07). Built against the OpenAPI EvalRun schema; BE-18 is not live yet, so this is not live-tested. */
export default function EvalPage() {
  const { t, language } = useI18n();
  const { data: runs, error } = useAdminData(listEvalRuns);
  const [compareId, setCompareId] = useState<string>("");

  const done = (runs ?? []).filter((r) => r.status === "success").sort((a, b) => a.started_at.localeCompare(b.started_at));
  const latest: EvalRun | undefined = done[done.length - 1];
  const base = done.find((r) => r.id === compareId);
  const checks = gateChecks(latest?.metrics);
  const passed = gatePassCount(latest?.metrics);
  const m = latest?.metrics;
  const deltas = base && latest ? metricDeltas(base.metrics, latest.metrics) : null;

  return (
    <div className="space-y-4">
      <header>
        <h1 className="font-serif text-[34px] leading-10">{t("eval.title")}</h1>
        <p className="text-slate">{t("eval.subtitle")}</p>
      </header>

      {runs === null && !error && <p className="text-slate">{t("common.loading")}</p>}
      {error && (
        <p role="alert" className="rounded-xl bg-ochre-tint px-3 py-2 text-[13px] text-ochre">
          {t("eval.unavailable")}
        </p>
      )}
      {runs && !latest && <p className="text-slate">{t("eval.noRuns")}</p>}

      {latest && (
        <>
          <section className="grid gap-3 md:grid-cols-3" aria-label={t("eval.gate")}>
            <div className="rounded-tile bg-oxblood p-[18px] text-surface">
              <div className="text-[14px] font-semibold">{t("eval.gate")}</div>
              <Gauge value={passed} max={checks.length} label={t("eval.gateLabel", { n: passed, total: checks.length })} />
              <div className="font-serif text-[34px] leading-9">
                {passed} / {checks.length}
              </div>
              <p className="mt-1 text-[13px] opacity-90">{passed === checks.length ? t("eval.gatePass") : t("eval.gateFail")}</p>
            </div>
            <Card className="md:col-span-2">
              <h2 className="mb-2 text-[14px] font-semibold">{t("eval.targets")}</h2>
              <table className="w-full text-left text-[12px]">
                <tbody>
                  {checks.map((c) => (
                    <tr key={c.key} className="border-t border-line first:border-t-0">
                      <td className="py-1.5">{c.label}</td>
                      <td className="font-mono text-muted">{c.target}</td>
                      <td className="text-right font-mono">{pct(c.value)}</td>
                      <td className="pl-3 text-right">
                        <Pill tone={c.pass ? "sage" : "brick"}>{c.pass ? t("eval.pass") : t("eval.fail")}</Pill>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          </section>

          <section className="grid gap-3 md:grid-cols-3">
            <Card>
              <h2 className="mb-2 text-[14px] font-semibold">{t("eval.retrieval")}</h2>
              <Bars
                data={[
                  { label: "Hit rate@1", value: m?.hit_rate_at_1 ?? 0 },
                  { label: "Hit rate@5", value: m?.hit_rate_at_5 ?? 0 },
                  { label: "Hit rate@10", value: m?.hit_rate_at_10 ?? 0 },
                  { label: "MRR", value: m?.mrr ?? 0 },
                ]}
                format={(v) => v.toFixed(2)}
              />
            </Card>
            <Card>
              <h2 className="mb-2 text-[14px] font-semibold">{t("eval.refusals")}</h2>
              <Donut
                caption={t("eval.refusalAccuracy")}
                centre={pct(m?.refusal_accuracy)}
                size={120}
                data={[
                  { label: t("eval.correct"), value: Math.round((m?.refusal_accuracy ?? 0) * 100) },
                  { label: t("eval.falseRefusals"), value: Math.round((m?.false_refusal_rate ?? 0) * 100) },
                ]}
              />
            </Card>
            <Card>
              <h2 className="mb-2 text-[14px] font-semibold">{t("eval.answers")}</h2>
              <Bars
                data={[
                  { label: t("eval.faithfulness"), value: m?.faithfulness ?? 0 },
                  { label: t("eval.relevance"), value: m?.answer_relevance ?? 0 },
                  { label: t("eval.citationPrecision"), value: m?.citation_precision ?? 0 },
                  { label: t("eval.language"), value: m?.language_accuracy ?? 0 },
                ]}
                format={(v) => v.toFixed(2)}
              />
            </Card>
          </section>

          {done.length > 1 && (
            <Card>
              <h2 className="mb-2 text-[14px] font-semibold">{t("eval.trend")}</h2>
              <Trend
                label={t("eval.trend")}
                xKey="date"
                data={done.map((r) => ({
                  date: formatDate(r.started_at, language),
                  faithfulness: r.metrics?.faithfulness ?? 0,
                  hit_rate_at_5: r.metrics?.hit_rate_at_5 ?? 0,
                }))}
                lines={[
                  { key: "faithfulness", label: t("eval.faithfulness") },
                  { key: "hit_rate_at_5", label: "Hit rate@5" },
                ]}
              />
            </Card>
          )}

          <Card>
            <div className="mb-2 flex items-center justify-between gap-3">
              <h2 className="text-[14px] font-semibold">{t("eval.runs")}</h2>
              <label className="flex items-center gap-2 text-[12px] text-slate">
                {t("eval.compareWith")}
                <select className="rounded-lg border border-line bg-surface px-2 py-1" value={compareId} onChange={(e) => setCompareId(e.target.value)}>
                  <option value="">–</option>
                  {done.slice(0, -1).map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.config_name ?? r.config_id.slice(0, 8)} · {formatDate(r.started_at, language)}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <table className="w-full text-left text-[12px]">
              <thead>
                <tr className="bg-canvas text-[11px] font-semibold text-slate">
                  <th className="rounded-l-[10px] px-3 py-2">{t("eval.col.config")}</th>
                  <th className="px-3 py-2">{t("eval.col.testSet")}</th>
                  <th className="px-3 py-2">{t("eval.col.started")}</th>
                  <th className="px-3 py-2">{t("eval.col.cost")}</th>
                  <th className="rounded-r-[10px] px-3 py-2">{t("table.status")}</th>
                </tr>
              </thead>
              <tbody>
                {(runs ?? []).map((r) => (
                  <tr key={r.id} className={r.id === latest.id ? "bg-terracotta-tint" : ""}>
                    <td className="px-3 py-2">{r.config_name ?? r.config_id.slice(0, 8)}</td>
                    <td className="px-3 py-2 font-mono">{r.test_set_version}</td>
                    <td className="px-3 py-2">{formatDate(r.started_at, language)}</td>
                    <td className="px-3 py-2">€{(r.cost_eur ?? 0).toFixed(2)}</td>
                    <td className="px-3 py-2">
                      <Pill tone={r.status === "success" ? "sage" : r.status === "failed" ? "brick" : "ochre"}>{r.status}</Pill>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {deltas && (
              <div className="mt-3">
                <h3 className="mb-1 text-[13px] font-semibold">{t("eval.deltas")}</h3>
                <ul className="flex flex-wrap gap-2 text-[12px]">
                  {Object.entries(deltas).map(([key, value]) => (
                    <li key={key}>
                      <Pill tone={value > 0 ? "sage" : value < 0 ? "brick" : "sand"}>
                        {key} {value > 0 ? "+" : ""}
                        {value}
                      </Pill>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </Card>
        </>
      )}
    </div>
  );
}
