"use client";

import { useEffect, useState } from "react";
import { Pill, formatDate } from "@/components/ui";
import { useI18n } from "@/lib/i18n";

interface FeedbackRow {
  id: string;
  rating: "up" | "down";
  reasons?: string[];
  comment?: string | null;
  question_text?: string | null;
  created_at: string;
  trace_id?: string | null;
}

export default function FeedbackPage() {
  const { t, language } = useI18n();
  const [rows, setRows] = useState<FeedbackRow[] | null>(null);

  useEffect(() => {
    fetch("/api/v1/admin/feedback", { credentials: "same-origin" })
      .then((response) => (response.ok ? response.json() : []))
      .then((data: FeedbackRow[]) => setRows(data))
      .catch(() => setRows([]));
  }, []);

  return (
    <div className="space-y-4">
      <h1 className="font-serif text-[34px] leading-10">{t("feedback.title")}</h1>
      {rows === null ? (
        <p className="text-slate">{t("common.loading")}</p>
      ) : rows.length === 0 ? (
        <p className="text-slate">{t("feedback.empty")}</p>
      ) : (
        <table className="tile w-full text-left text-[12px]">
          <thead>
            <tr className="text-[11px] font-semibold text-slate">
              <th className="px-3 py-2">Date</th>
              <th className="px-3 py-2">Rating</th>
              <th className="px-3 py-2">{t("feedback.reasons")}</th>
              <th className="px-3 py-2">Comment</th>
              <th className="px-3 py-2">Trace</th>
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
      )}
    </div>
  );
}
