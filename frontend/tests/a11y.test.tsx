import axe from "axe-core";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ChatPage from "@/app/chat/page";
import LoginPage from "@/app/login/page";
import PrivacyPage from "@/app/privacy/page";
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
  adminLogin: vi.fn(),
  ApiRequestError: class extends Error {},
}));
vi.mock("@/lib/api", () => api);
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/" }));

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
const events: ChatEvent[] = [
  { event: "meta", data: { message_id: "m1", conversation_id: "c1", trace_id: "t", answer_language: "en" } },
  { event: "token", data: { text: "The belt may fail [1]." } },
  { event: "sources", data: { cited: [card], also_retrieved: [{ ...card, n: undefined, record_id: "recall:2" }] } },
  { event: "done", data: { answer_type: "answer", flags: [] } },
];

// jsdom cannot compute colours or layout, so contrast is checked by hand against ux-design.md 5.5 and in the Lighthouse run.
async function violations(container: HTMLElement) {
  const result = await axe.run(container, { rules: { "color-contrast": { enabled: false }, region: { enabled: false } } });
  return result.violations.filter((v) => v.impact === "serious" || v.impact === "critical").map((v) => `${v.id}: ${v.nodes.map((n) => n.html).join(" | ")}`);
}

beforeEach(() => {
  api.getFilters.mockResolvedValue({ makes: [], components: [] });
  api.listConversations.mockResolvedValue([{ id: "c1", title: "Seat belts", updated_at: "2026-12-01T10:00:00Z" }]);
  api.streamChat.mockImplementation(async function* () {
    for (const e of events) yield e;
  });
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("NFR-USE-02 accessibility (axe-core, zero serious or critical)", () => {
  it("NFR_USE_02 empty chat screen", async () => {
    const { container } = render(
      <TooltipProvider>
        <ChatPage />
      </TooltipProvider>,
    );
    await screen.findByText("Seat belts");
    expect(await violations(container)).toEqual([]);
  });

  it("NFR_USE_02 answer with the sources panel open", async () => {
    const { container } = render(
      <TooltipProvider>
        <ChatPage />
      </TooltipProvider>,
    );
    const box = screen.getByRole("textbox");
    fireEvent.change(box, { target: { value: "seat belts" } });
    fireEvent.keyDown(box, { key: "Enter" });
    await screen.findByRole("complementary");
    expect(await violations(container)).toEqual([]);
  });

  it("NFR_USE_02 login and privacy pages", async () => {
    const login = render(<LoginPage />);
    expect(await violations(login.container)).toEqual([]);
    cleanup();
    const privacy = render(<PrivacyPage />);
    expect(await violations(privacy.container)).toEqual([]);
  });

  it("NFR_USE_02 chips and icon buttons have accessible names, panel is a labelled landmark", async () => {
    render(
      <TooltipProvider>
        <ChatPage />
      </TooltipProvider>,
    );
    const box = screen.getByRole("textbox");
    fireEvent.change(box, { target: { value: "q" } });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(await screen.findByRole("complementary", { name: "Sources" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Source 1: Recall 23V456000" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Close sources" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument();
  });
});
