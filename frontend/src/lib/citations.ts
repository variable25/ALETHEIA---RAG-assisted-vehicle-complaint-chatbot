/** Split answer text into plain text and citation markers like [1] or [2][3] (FR-GEN-03 format). */
export type AnswerPart = { kind: "text"; text: string } | { kind: "cite"; n: number };

const MARKER = /\[(\d{1,2})\]/g;

export function splitCitations(text: string): AnswerPart[] {
  const parts: AnswerPart[] = [];
  let last = 0;
  for (const match of text.matchAll(MARKER)) {
    const index = match.index ?? 0;
    if (index > last) parts.push({ kind: "text", text: text.slice(last, index) });
    parts.push({ kind: "cite", n: Number(match[1]) });
    last = index + match[0].length;
  }
  if (last < text.length) parts.push({ kind: "text", text: text.slice(last) });
  return parts;
}

/** Markers that no source card backs are shown as plain text, never as a citation chip. */
export function knownCitations(parts: AnswerPart[], known: Set<number>): AnswerPart[] {
  return parts.map((part) =>
    part.kind === "cite" && !known.has(part.n) ? { kind: "text", text: `[${part.n}]` } : part,
  );
}

/** Active filters as a short readable line, e.g. "FORD F-150 · 2020–2023 · Brakes". */
export function describeFilters(filters: {
  make?: string;
  model?: string;
  year_from?: number;
  year_to?: number;
  components?: string[];
}): string {
  const parts: string[] = [];
  if (filters.make) parts.push([filters.make, filters.model].filter(Boolean).join(" "));
  if (filters.year_from || filters.year_to) {
    parts.push(
      filters.year_from && filters.year_to && filters.year_from !== filters.year_to
        ? `${filters.year_from}–${filters.year_to}`
        : String(filters.year_from ?? filters.year_to),
    );
  }
  if (filters.components?.length) parts.push(filters.components.join(", "));
  return parts.join(" · ");
}
