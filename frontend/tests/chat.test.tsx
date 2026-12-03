import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ChatPage from "@/app/chat/page";
import { TooltipProvider } from "@/components/ui/tooltip";
import type { ChatEvent } from "@/lib/types";

const api = vi.hoisted(() => ({
  streamChat: vi.fn(),
  getFilters: vi.fn(),
  listConversations: vi.fn(),
  getConversation: vi.fn(),
  deleteConversation: vi.fn(),
  getRecord: vi.fn(),
  sendFeedback: vi.fn(),
}));
vi.mock("@/lib/api", () => api);

const meta: ChatEvent = { event: "meta", data: { message_id: "m1", conversation_id: "c1", trace_id: "t-1", answer_language: "en" } };
const card = {
  n: 1,
  record_id: "recall:23V456000",
  type: "recall" as const,
  source_id: "23V456000",
  title: "Seat belt",
  vehicle_summary: "Tesla Model 3 · 2022",
  components: ["Seat belts"],
  excerpt: "The belt may not latch.",
  offsets: [0, 5] as [number, number],
};

function script(events: ChatEvent[]) {
  api.streamChat.mockImplementation(async function* () {
    for (const e of events) yield e;
  });
}

async function ask(text: string) {
  render(
    <TooltipProvider>
      <ChatPage />
    </TooltipProvider>,
  );
  const box = screen.getByRole("textbox");
  fireEvent.change(box, { target: { value: text } });
  fireEvent.keyDown(box, { key: "Enter" });
}

beforeEach(() => {
  api.getFilters.mockResolvedValue({ makes: [], components: [] });
  api.listConversations.mockResolvedValue([]);
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("FR-UI-01 sources panel rules (D-15)", () => {
  it("FR_UI_01 opens the panel and shows the toggle for an answer with citations", async () => {
    script([
      meta,
      { event: "token", data: { text: "The belt may fail [1]." } },
      { event: "sources", data: { cited: [card], also_retrieved: [] } },
      { event: "done", data: { answer_type: "answer", flags: [], citations: [{ n: 1, record_id: card.record_id, chunk_id: "c", offsets: [0, 5] }] } },
    ]);
    await ask("seat belt recalls");
    expect(await screen.findByRole("complementary", { name: "Sources" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Sources · 1/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Source 1: Recall 23V456000" })).toBeInTheDocument();
  });

  it("FR_UI_01 keeps the panel closed and the toggle hidden for small talk", async () => {
    script([
      meta,
      { event: "token", data: { text: "Hello! Ask me about recalls." } },
      { event: "sources", data: { cited: [], also_retrieved: [] } },
      { event: "done", data: { answer_type: "small_talk", flags: [] } },
    ]);
    await ask("hi");
    await screen.findAllByText("Hello! Ask me about recalls.");
    expect(screen.queryByRole("complementary")).toBeNull();
    expect(screen.queryByRole("button", { name: /Sources ·/ })).toBeNull();
    expect(screen.getByText(/Instant reply/)).toBeInTheDocument();
  });

  it("FR_UI_01 opens the panel for a refusal with no citations", async () => {
    script([
      meta,
      { event: "token", data: { text: "The data does not cover this." } },
      {
        event: "sources",
        data: { cited: [], also_retrieved: [], no_sources: { records_searched: 50, best_score: 0.21, threshold: 0.45, llm_called: false, suggestions: ["Ask about Ford brakes"] } },
      },
      { event: "done", data: { answer_type: "refusal", flags: [] } },
    ]);
    await ask("lottery numbers");
    expect(await screen.findByText("No supporting sources found")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Sources · 0/ })).toBeInTheDocument();
    expect(screen.getByText(/can.t answer that from the data/)).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Ask about Ford brakes" }).length).toBeGreaterThan(0);
  });

  it("FR_UI_10 shows a timeout card with trace id and no panel", async () => {
    script([meta, { event: "error", data: { code: "llm_timeout", message: "x", trace_id: "t-9" } }]);
    await ask("anything");
    expect(await screen.findByText("That took too long")).toBeInTheDocument();
    expect(screen.getByText(/t-9/)).toBeInTheDocument();
    expect(screen.queryByRole("complementary")).toBeNull();
    expect(screen.getByRole("button", { name: /Retry/ })).toBeInTheDocument();
  });

  it("FR_UI_10 offers Clear filters when no records match", async () => {
    script([meta, { event: "error", data: { code: "no_matching_records", message: "none" } }]);
    await ask("anything");
    expect(await screen.findByRole("button", { name: "Clear filters" })).toBeInTheDocument();
  });

  it("FR_UI_10 shows the rate-limit banner with the seconds", async () => {
    script([{ event: "error", data: { code: "rate_limited", message: "slow down", retry_after: 12 } }]);
    await ask("anything");
    expect(await screen.findByRole("alert")).toHaveTextContent("12");
  });

  it("FR_UI_01 Esc closes the panel and the toggle reopens it", async () => {
    script([
      meta,
      { event: "token", data: { text: "Answer [1]." } },
      { event: "sources", data: { cited: [card], also_retrieved: [] } },
      { event: "done", data: { answer_type: "answer", flags: [] } },
    ]);
    await ask("q");
    await screen.findByRole("complementary");
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("complementary")).toBeNull());
    fireEvent.click(screen.getByRole("button", { name: /Sources · 1/ }));
    expect(await screen.findByRole("complementary")).toBeInTheDocument();
  });

  it("FR_UI_04 a marker without a source card stays plain text, not a chip", async () => {
    script([
      meta,
      { event: "token", data: { text: "Known [1] unknown [7]." } },
      { event: "sources", data: { cited: [card], also_retrieved: [] } },
      { event: "done", data: { answer_type: "answer", flags: [] } },
    ]);
    await ask("q");
    await screen.findByRole("button", { name: "Source 1: Recall 23V456000" });
    expect(screen.queryByRole("button", { name: /Source 7/ })).toBeNull();
    expect(screen.getAllByText(/unknown \[7\]/).length).toBeGreaterThan(0);
  });
  it("FR_UI_08 shows the refusal sentence once even when the backend text repeats the heading", async () => {
    script([
      meta,
      { event: "token", data: { text: "I can't answer that from the data. The data covers cars only." } },
      { event: "sources", data: { cited: [], also_retrieved: [], no_sources: { records_searched: 179439 } } },
      { event: "done", data: { answer_type: "refusal", flags: [] } },
    ]);
    await ask("pizza");
    await screen.findByText("The data covers cars only.");
    expect(screen.getAllByText(/can.t answer that from the data/)).toHaveLength(2); // heading + sr-only live region
    expect(screen.getByText("179,439")).toBeInTheDocument();
  });
  it("FR_FB_02 thumbs-down shows the reasons even after a thumbs-up", async () => {
    api.sendFeedback.mockResolvedValue(undefined);
    script([
      meta,
      { event: "token", data: { text: "Answer [1]." } },
      { event: "sources", data: { cited: [card], also_retrieved: [] } },
      { event: "done", data: { answer_type: "answer", flags: [] } },
    ]);
    await ask("q");
    fireEvent.click(await screen.findByRole("button", { name: "Helpful" }));
    await screen.findByText("Thanks for the feedback");
    fireEvent.click(screen.getByRole("button", { name: "Not helpful" }));
    expect(await screen.findByText("What was wrong?")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Wrong facts" })).toBeInTheDocument();
    expect(screen.queryByText("Thanks for the feedback")).toBeNull();
  });
});
