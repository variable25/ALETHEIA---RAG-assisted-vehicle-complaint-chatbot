"use client";

import { ArrowLeft } from "lucide-react";
import Link from "next/link";
import { use } from "react";
import { RecordLoader } from "@/components/sources";
import { useI18n } from "@/lib/i18n";

/** Direct link to a record (full width record view, FR-UI-05). Offsets can be passed as ?s=…&e=… to highlight a passage. */
export default function RecordPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const { t } = useI18n();
  const decoded = decodeURIComponent(id);
  let offsets: [number, number] | undefined;
  if (typeof window !== "undefined") {
    const query = new URLSearchParams(window.location.search);
    const start = Number(query.get("s"));
    const end = Number(query.get("e"));
    if (Number.isFinite(start) && Number.isFinite(end) && end > start && query.has("s")) offsets = [start, end];
  }
  return (
    <main className="mx-auto max-w-[760px] px-6 py-10">
      <Link href="/chat" className="mb-6 inline-flex items-center gap-1 text-[13px] font-medium text-terracotta">
        <ArrowLeft size={14} aria-hidden="true" /> {t("common.back")}
      </Link>
      <RecordLoader id={decoded} offsets={offsets} />
    </main>
  );
}
