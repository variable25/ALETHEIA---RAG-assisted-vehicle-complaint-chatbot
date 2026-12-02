"use client";

import { useState } from "react";
import { Pill, formatDate } from "@/components/common";
import { Card } from "@/components/ui/card";
import { listFeedback } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { useAdminData } from "@/lib/use-admin-data";

const FILTERS = ["all", "up", "down"] as const;

export default function FeedbackPage() {
  const { t, language } = useI18n();
  const [rating, setRating] = useState<(typeof FILTERS)[number]>("all");
  const { data: rows, error } = useAdminData(() => listFeedback({ rating: rating === "all" ? undefined : rating }), [rating]);

  return (
    <div className="space-y-4">
      <header className="flex items-start justify-between gap-4">
        <h1 className="font-serif text-[34px] leading-10">{t("feedback.title")}</h1>
        <div role="group" aria-label={t("feedback.filter")} className="flex rounded-full bg-sand p-0.5">
          {FILTERS.map((f) => (
            <button key={f} type="button" aria-pressed={rating === f} onClick={() => setRating(f)}
              className={`rounded-full px-3 py-1 text-[12px] font-semibold ${rating === f ? "bg-surface" : "text-cocoa"}`}>
              {t(`feedback.filter.${f}`)}
            </button>
          ))}
        </div>
      </header>
      {error && (
        <p role="alert" className="rounded-xl bg-ochre-tint px-3 py-2 text-[13px] text-ochre">
          {t("error.generic.text")}
        </p>
      )}
      {rows === null && !error ? (
        <p className="text-slate">{t("common.loading")}</p>
      ) : rows && rows.length === 0 ? (
        <p className="text-slate">{t("feedback.empty")}</p>
      ) : (
        rows && (
          <Card>
            <table className="w-full text-left text-[12px]">
              <thead>
                <tr className="bg-canvas text-[11px] font-semibold text-slate">
                  <th className="rounded-l-[10px] px-3 py-2">{t("feedback.col.date")}</th>
                  <th className="px-3 py-2">{t("feedback.col.rating")}</th>
                  <th className="px-3 py-2">{t("feedback.reasons")}</th>
                  <th className="px-3 py-2">{t("feedback.col.comment")}</th>
                  <th className="rounded-r-[10px] px-3 py-2">{t("table.trace")}</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.id} className="border-t border-line">
                    <td className="px-3 py-2">{formatDate(row.created_at, language)}</td>
                    <td className="px-3 py-2">
                      <Pill tone={row.rating === "up" ? "sage" : "brick"}>{row.rating === "up" ? t("feedback.up") : t("feedback.down")}</Pill>
                    </td>
                    <td className="px-3 py-2">{(row.reasons ?? []).map((r) => t(`feedback.reason.${r}`)).join(", ")}</td>
                    <td className="px-3 py-2">{row.comment ?? ""}</td>
                    <td className="px-3 py-2 font-mono">{row.trace_id ?? ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        )
      )}
    </div>
  );
}
