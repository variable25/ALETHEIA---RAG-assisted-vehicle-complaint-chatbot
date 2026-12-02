"use client";

import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { Orb } from "@/components/ui";
import { adminLogin, ApiRequestError } from "@/lib/api";
import { useI18n } from "@/lib/i18n";

export default function LoginPage() {
  const { t } = useI18n();
  const router = useRouter();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setMessage(null);
    try {
      await adminLogin(username, password);
      router.push("/admin");
    } catch (error) {
      if (error instanceof ApiRequestError && error.status === 429) {
        setMessage(t("login.locked", { minutes: Math.max(1, Math.ceil((error.body?.retry_after ?? 900) / 60)) }));
      } else {
        setMessage(t("login.failed"));
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="relative flex min-h-screen items-center justify-center overflow-hidden bg-gradient-to-br from-canvas to-[#EADBD1] px-4">
      <div aria-hidden="true" className="pointer-events-none absolute -left-20 top-10 h-72 w-72 rounded-full bg-clay/55 blur-[150px]" />
      <div aria-hidden="true" className="pointer-events-none absolute right-0 top-1/3 h-80 w-80 rounded-full bg-terracotta/30 blur-[170px]" />
      <div aria-hidden="true" className="pointer-events-none absolute bottom-0 left-1/3 h-72 w-72 rounded-full bg-oxblood/10 blur-[160px]" />
      <form onSubmit={submit} className="relative w-full max-w-[440px] space-y-4 rounded-login border border-white/60 bg-white/60 p-10 shadow-login backdrop-blur-xl">
        <div className="flex flex-col items-center gap-3">
          <Orb size={64} />
          <h1 className="font-serif text-[36px] leading-[42px]">{t("login.welcome")}</h1>
        </div>
        {message && (
          <div role="alert" className="rounded-xl bg-oxblood-tint px-3 py-2 text-[13px] text-oxblood">
            {message}
          </div>
        )}
        <label className="block text-[13px] font-medium text-slate">
          {t("login.username")}
          <input className="mt-1 w-full rounded-[14px] border border-line bg-surface px-3 py-2.5 text-[15px]" autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} required />
        </label>
        <label className="block text-[13px] font-medium text-slate">
          {t("login.password")}
          <input className="mt-1 w-full rounded-[14px] border border-line bg-surface px-3 py-2.5 text-[15px]" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required />
        </label>
        <button type="submit" disabled={busy} className="btn-oxblood w-full !rounded-[14px] !py-3">
          {t("login.signIn")}
        </button>
      </form>
    </main>
  );
}
