"use client";

import { ChevronRight } from "lucide-react";
import { useState, type ReactNode } from "react";

export function Orb({ size = 28, pulse = false }: { size?: number; pulse?: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={`orb inline-block shrink-0 ${pulse ? "orb-pulse" : ""}`}
      style={{ width: size, height: size, boxShadow: size >= 64 ? "0 18px 40px -6px rgba(141,91,76,0.35)" : undefined }}
    />
  );
}

export function Collapsible({ title, children }: { title: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <button
        type="button"
        className="flex w-full items-center gap-1 rounded-lg py-1 text-left text-[13px] font-medium text-slate hover:text-ink"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <ChevronRight size={14} className={`transition-transform ${open ? "rotate-90" : ""}`} aria-hidden="true" />
        {title}
      </button>
      {open && <div className="mt-2 space-y-2">{children}</div>}
    </div>
  );
}

export function TypeBadge({ type, label }: { type: "recall" | "complaint"; label: string }) {
  return (
    <span
      className={`rounded-md px-2 py-0.5 text-[11px] font-semibold ${
        type === "recall" ? "bg-oxblood-tint text-oxblood" : "bg-sand text-cocoa"
      }`}
    >
      {label}
    </span>
  );
}

export function Pill({ tone, children }: { tone: "sage" | "ochre" | "brick" | "sand"; children: ReactNode }) {
  const classes = {
    sage: "bg-sage-tint text-sage",
    ochre: "bg-ochre-tint text-ochre",
    brick: "bg-brick-tint text-brick",
    sand: "bg-sand text-cocoa",
  }[tone];
  return <span className={`rounded-full px-2.5 py-0.5 text-[12px] font-semibold ${classes}`}>{children}</span>;
}

export function formatDate(value: string | undefined | null, language: string): string {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleDateString(language === "de" ? "de-DE" : "en-GB", { year: "numeric", month: "short", day: "numeric" });
}
