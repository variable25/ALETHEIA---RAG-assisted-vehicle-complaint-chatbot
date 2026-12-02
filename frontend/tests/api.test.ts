import { afterEach, describe, expect, it, vi } from "vitest";
import { sendFeedback, streamChat } from "@/lib/api";

afterEach(() => vi.unstubAllGlobals());

describe("FR-FB-01 api client", () => {
  it("FR_FB_01 accepts a 201 response with an empty body", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 201 })));
    await expect(sendFeedback({ message_id: "m", rating: "up" })).resolves.toBeUndefined();
  });

  it("raises ApiRequestError with the contract error body", async () => {
    const body = { error: { code: "not_found", message: "gone" } };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status: 404 })));
    await expect(sendFeedback({ message_id: "m", rating: "up" })).rejects.toMatchObject({ status: 404, body: body.error });
  });

  it("FR_GEN_05 turns an HTTP 429 before the stream into an error event with retry_after", async () => {
    const body = { error: { code: "rate_limited", message: "slow", retry_after: 30 } };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status: 429 })));
    const events = [];
    for await (const e of streamChat({ question: "hi" })) events.push(e);
    expect(events).toEqual([{ event: "error", data: { code: "rate_limited", message: "slow", trace_id: undefined, retry_after: 30 } }]);
  });

  it("FR_GEN_05 sends the question, filters and UI language to /api/v1/chat", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response("", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    for await (const e of streamChat({ question: "q", filters: { make: "FORD" }, uiLanguage: "de" })) void e;
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/v1/chat");
    expect(JSON.parse(init.body)).toMatchObject({ question: "q", filters: { make: "FORD" }, ui_language: "de" });
  });
});
