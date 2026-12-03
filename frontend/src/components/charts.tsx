"use client";

import { Line, LineChart, Pie, PieChart, ResponsiveContainer, Cell, CartesianGrid, XAxis, YAxis, Tooltip as ChartTooltip } from "recharts";

// Series order from design-spec 1.1: oxblood, terracotta, clay, mushroom, taupe (sage/brick only for pass/fail).
export const SERIES = ["#5A2A27", "#8D5B4C", "#C99A86", "#A5978B", "#C4BBAF"];

export interface Slice {
  label: string;
  value: number;
}

/** Donut (inner radius 66 %) with a serif centre value and a legend of dot, label and value (design-spec 3.5). */
export function Donut({ data, centre, caption, size = 140 }: { data: Slice[]; centre: string; caption: string; size?: number }) {
  const total = data.reduce((sum, d) => sum + d.value, 0);
  const shown = total > 0 ? data : [{ label: "", value: 1 }];
  return (
    <div className="flex items-center gap-4">
      <div className="relative shrink-0" style={{ width: size, height: size }} role="img" aria-label={`${caption}: ${data.map((d) => `${d.label} ${d.value}`).join(", ")}`}>
        <div aria-hidden="true">
        <PieChart width={size} height={size}>
          <Pie data={shown} dataKey="value" innerRadius="66%" outerRadius="100%" paddingAngle={total > 0 ? 2 : 0} stroke="none" isAnimationActive={false}>
            {shown.map((_, i) => (
              <Cell key={i} fill={total > 0 ? SERIES[i % SERIES.length] : "#EDE7E1"} />
            ))}
          </Pie>
        </PieChart>
        </div>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
          <span className="font-serif text-[24px] leading-7">{centre}</span>
          <span className="text-[10px] text-muted">{caption}</span>
        </div>
      </div>
      <ul className="space-y-1 text-[12px]">
        {data.map((d, i) => (
          <li key={d.label} className="flex items-center gap-2">
            <span aria-hidden="true" className="h-2 w-2 rounded-full" style={{ background: SERIES[i % SERIES.length] }} />
            <span className="text-slate">{d.label}</span>
            <span className="ml-auto pl-3 font-medium">{d.value.toLocaleString("en-GB")}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Horizontal bars as plain markup: exact widths, no layout shift, readable by screen readers. */
export function Bars({ data, format = (v: number) => String(v) }: { data: Slice[]; format?: (v: number) => string }) {
  const max = Math.max(1, ...data.map((d) => d.value));
  return (
    <ul className="space-y-2">
      {data.map((d, i) => (
        <li key={d.label} className="text-[12px]">
          <div className="mb-0.5 flex justify-between">
            <span className="text-slate">{d.label}</span>
            <span className="font-medium">{format(d.value)}</span>
          </div>
          <div className="h-2 rounded-full bg-sand">
            <div className="h-2 rounded-full" style={{ width: `${(d.value / max) * 100}%`, background: SERIES[i % SERIES.length] }} />
          </div>
        </li>
      ))}
    </ul>
  );
}

/** 2 px terracotta sparkline, 80-150 wide (KPI tiles). */
export function Sparkline({ values, width = 120, height = 30, label }: { values: number[]; width?: number; height?: number; label: string }) {
  if (values.length < 2) return null;
  const data = values.map((v, i) => ({ i, v }));
  return (
    <div role="img" aria-label={label}>
      <div aria-hidden="true">
      <LineChart width={width} height={height} data={data}>
        <Line type="monotone" dataKey="v" stroke="#8D5B4C" strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
      </div>
    </div>
  );
}

/** Trend line: dashed gridlines, 2.5 px lines, 3.5 px dots with surface fill (design-spec 3.5). */
export function Trend({ data, xKey, lines, label, height = 200 }: { data: Record<string, number | string>[]; xKey: string; lines: { key: string; label: string }[]; label: string; height?: number }) {
  return (
    <div style={{ width: "100%", height }} role="img" aria-label={label}>
      <ResponsiveContainer aria-hidden="true">
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
          <CartesianGrid stroke="#E2DAD2" strokeDasharray="4 4" vertical={false} />
          <XAxis dataKey={xKey} tick={{ fontSize: 11, fill: "#72625A" }} axisLine={false} tickLine={false} />
          <YAxis tick={{ fontSize: 11, fill: "#72625A" }} axisLine={false} tickLine={false} />
          <ChartTooltip />
          {lines.map((line, i) => (
            <Line key={line.key} type="monotone" dataKey={line.key} name={line.label} stroke={SERIES[i % SERIES.length]} strokeWidth={2.5} dot={{ r: 3.5, fill: "#FFFDFB", strokeWidth: 2 }} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Semicircle gauge for the release gate (design-spec 3.5 insight card): track white 18 %, fill #F3D9CC. */
export function Gauge({ value, max, label }: { value: number; max: number; label: string }) {
  const ratio = max > 0 ? Math.min(1, value / max) : 0;
  const r = 70;
  const arc = Math.PI * r;
  return (
    <svg viewBox="0 0 180 100" width="180" height="100" role="img" aria-label={label}>
      <path d="M 20 90 A 70 70 0 0 1 160 90" fill="none" stroke="rgba(255,255,255,0.18)" strokeWidth="14" strokeLinecap="round" />
      <path d="M 20 90 A 70 70 0 0 1 160 90" fill="none" stroke="#F3D9CC" strokeWidth="14" strokeLinecap="round" strokeDasharray={`${arc * ratio} ${arc}`} />
    </svg>
  );
}
