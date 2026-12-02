import { describe, expect, it } from "vitest";
import { SseParser } from "@/lib/sse";

const block = (event: string, data: unknown) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

describe("FR-GEN-05 SSE parser", () => {
  it("parses a full answer stream in order", () => {
    const parser = new SseParser();
    const events = parser.push(
      block("meta", { message_id: "m", conversation_id: "c", trace_id: "t", answer_language: "en" }) +
        block("token", { text: "Hello " }) +
        block("token", { text: "[1]" }) +
        block("sources", { cited: [], also_retrieved: [] }) +
        block("done", { answer_type: "answer", flags: [] }),
    );
    expect(events.map((e) => e.event)).toEqual(["meta", "token", "token", "sources", "done"]);
  });

  it("handles an event split across chunks", () => {
    const parser = new SseParser();
    const text = block("token", { text: "split" });
    expect(parser.push(text.slice(0, 12))).toEqual([]);
    const events = parser.push(text.slice(12));
    expect(events).toEqual([{ event: "token", data: { text: "split" } }]);
  });

  it("ignores comments, unknown events and broken JSON", () => {
    const parser = new SseParser();
    const events = parser.push(": keep-alive\n\nevent: other\ndata: {}\n\nevent: token\ndata: {oops\n\n");
    expect(events).toEqual([]);
  });

  it("accepts CRLF line endings", () => {
    const parser = new SseParser();
    const events = parser.push('event: token\r\ndata: {"text":"x"}\r\n\r\n');
    expect(events).toHaveLength(1);
  });
});
