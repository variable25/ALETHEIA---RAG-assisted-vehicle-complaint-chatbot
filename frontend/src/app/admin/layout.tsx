"use client";

import { Coins, Database, Gauge, Layers, LogOut, MessageSquare } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import type { ReactNode } from "react";
import { Orb } from "@/components/common";
import { adminLogout } from "@/lib/api";
import { useI18n } from "@/lib/i18n";

const NAV = [
  { href: "/admin", key: "admin.nav.ingestion", icon: Database },
  { href: "/admin/configs", key: "admin.nav.configs", icon: Layers },
  { href: "/admin/eval", key: "admin.nav.eval", icon: Gauge },
  { href: "/admin/feedback", key: "admin.nav.feedback", icon: MessageSquare },
  { href: "/admin/costs", key: "admin.nav.cost", icon: Coins },
] as const;

export default function AdminLayout({ children }: { children: ReactNode }) {
  const { t } = useI18n();
  const pathname = usePathname();
  const router = useRouter();
  return (
    <div className="flex min-h-screen bg-canvas">
      <nav aria-label={t("admin.title")} className="flex w-[232px] shrink-0 flex-col gap-3 bg-sand px-3.5 py-5">
        <div className="flex items-center gap-2 px-1">
          <Orb size={26} />
          <span className="font-serif text-[22px]">{t("brand")}</span>
          <span className="rounded-full bg-surface px-2 py-0.5 text-[11px] font-semibold text-cocoa">{t("admin.title")}</span>
        </div>
        <ul className="mt-2 space-y-1">
          {NAV.map(({ href, key, icon: Icon }) => (
            <li key={href}>
              <Link
                href={href}
                aria-current={pathname === href ? "page" : undefined}
                className={`flex items-center gap-2 rounded-xl px-3 py-2 text-[14px] ${pathname === href ? "bg-surface font-semibold" : "text-cocoa hover:bg-canvas"}`}
              >
                <Icon size={16} aria-hidden="true" /> {t(key)}
              </Link>
            </li>
          ))}
        </ul>
        <div className="mt-auto space-y-1 text-[13px]">
          <Link href="/chat" className="block rounded-xl px-3 py-2 text-cocoa hover:bg-canvas">
            {t("admin.nav.chat")}
          </Link>
          <button
            type="button"
            className="flex w-full items-center gap-2 rounded-xl px-3 py-2 text-left text-cocoa hover:bg-canvas"
            onClick={async () => {
              await adminLogout().catch(() => undefined);
              router.push("/login");
            }}
          >
            <LogOut size={14} aria-hidden="true" /> {t("admin.signOut")}
          </button>
        </div>
      </nav>
      <main className="min-w-0 flex-1 px-8 py-[26px]">
        <div className="mx-auto max-w-[1144px]">{children}</div>
      </main>
    </div>
  );
}
