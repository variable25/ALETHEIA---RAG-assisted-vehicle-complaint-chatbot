"use client";

import Link from "next/link";
import { useI18n } from "@/lib/i18n";

export default function PrivacyPage() {
  const { t } = useI18n();
  return (
    <main className="mx-auto max-w-[760px] px-6 py-12">
      <Link href="/chat" className="text-[13px] font-medium text-terracotta underline">
        {t("common.back")}
      </Link>
      <h1 className="mt-4 font-serif text-[34px] leading-[40px]">{t("privacy.title")}</h1>
      <div className="mt-6 space-y-4 text-[15px] leading-[23px]">
        <p>{t("privacy.body1")}</p>
        <p>{t("privacy.body2")}</p>
        <p>{t("privacy.body3")}</p>
        <p>{t("privacy.body4")}</p>
        <p>{t("privacy.body5")}</p>
        <p>{t("privacy.body6")}</p>
        <p>{t("privacy.body7")}</p>
      </div>
    </main>
  );
}
