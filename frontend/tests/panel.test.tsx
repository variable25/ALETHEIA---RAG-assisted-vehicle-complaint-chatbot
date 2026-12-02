import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { SourcesPanel } from "@/components/sources";
import type { SourcesEvent } from "@/lib/types";

const card = {
  n: 1,
  record_id: "recall:23V456000",
  type: "recall" as const,
  source_id: "23V456000",
  title: "Seat belt recall",
  vehicle_summary: "Tesla Model 3 · 2022",
  components: ["Seat belts & seats"],
  excerpt: "The seat belt may not latch.",
  offsets: [0, 10] as [number, number],
};

function renderPanel(sources: SourcesEvent) {
  return render(
    <SourcesPanel sources={sources} activeN={null} onHover={vi.fn()} onClose={vi.fn()} openCard={null} onOpenCard={vi.fn()} onBack={vi.fn()} />,
  );
}

describe("FR-UI-04 sources panel", () => {
  it("lists cited sources and opens one on click", () => {
    const onOpenCard = vi.fn();
    render(
      <SourcesPanel sources={{ cited: [card], also_retrieved: [] }} activeN={null} onHover={vi.fn()} onClose={vi.fn()} openCard={null} onOpenCard={onOpenCard} onBack={vi.fn()} />,
    );
    fireEvent.click(screen.getByText("Tesla Model 3 · 2022"));
    expect(onOpenCard).toHaveBeenCalledWith(card);
  });

  it("shows 'No supporting sources found' for a refusal", () => {
    renderPanel({ cited: [], also_retrieved: [], no_sources: { records_searched: 50, best_score: 0.21, threshold: 0.45, llm_called: false } });
    expect(screen.getByText("No supporting sources found")).toBeInTheDocument();
    expect(screen.getByText("0.21 / 0.45")).toBeInTheDocument();
  });
});
