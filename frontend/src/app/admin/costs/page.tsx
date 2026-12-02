"use client";

import { Trend } from "@/components/charts";
import { formatDate } from "@/components/common";
import { Card } from "@/components/ui/card";
import { getCosts } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import { useAdminData } from "@/lib/use-admin-data";

/** Daily cost vs the cap (FR-OBS-02, NFR-SEC-08). The response shape is an open object in the contract; read defensively. */
export default function CostsPage() {
  const { t, language } = useI18n();
  const { data, error } = useAdminData(getCosts);
  const today = data?.today_eur ?? 0;
  const cap = data?.cap_eur ?? 0;
  const ratio = cap > 0 ? Math.min(1, today / cap) : 0;

  return (
    <div className="space-y-4">
      <header>
        <h1 className="font-serif text-[34px] leading-10">{t("costs.title")}</h1>
        <p className="text-slate">{t("costs.subtitle")}</p>
      </header>
      {data === null && !error && <p className="text-slate">{t("common.loading")}</p>}
      {error && (
        <p role="alert" className="rounded-xl bg-ochre-tint px-3 py-2 text-[13px] text-ochre">
          {t("costs.unavailable")}
        </p>
      )}
      {data && (
        <>
          <Card>
            <div className="text-[14px] font-semibold">{t("costs.today")}</div>
            <div className="mt-2 font-serif text-[34px] leading-9">
              €{today.toFixed(2)} <span className="text-[18px] text-muted">/ €{cap.toFixed(2)}</span>
            </div>
            <div className="mt-3 h-2 rounded-full bg-sand" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(ratio * 100)} aria-label={t("costs.today")}>
              <div className={`h-2 rounded-full ${ratio >= 0.9 ? "bg-brick" : "bg-terracotta"}`} style={{ width: `${ratio * 100}%` }} />
            </div>
          </Card>
          {data.daily && data.daily.length > 0 && (
            <Card>
              <h2 className="mb-2 text-[14px] font-semibold">{t("costs.daily")}</h2>
              <Trend xKey="date" data={data.daily.map((d) => ({ date: formatDate(d.date, language), cost: d.cost_eur }))} lines={[{ key: "cost", label: "€" }]} />
            </Card>
          )}
        </>
      )}
    </div>
  );
}
