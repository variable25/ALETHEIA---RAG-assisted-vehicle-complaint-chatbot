import { describe, expect, it } from "vitest";
import { describeFilters, knownCitations, splitCitations } from "@/lib/citations";

describe("FR-GEN-03 citation markers", () => {
  it("splits text around [n] markers", () => {
    expect(splitCitations("Brakes failed [1][2]. Fixed.")).toEqual([
      { kind: "text", text: "Brakes failed " },
      { kind: "cite", n: 1 },
      { kind: "cite", n: 2 },
      { kind: "text", text: ". Fixed." },
    ]);
  });

  it("turns markers without a source card into plain text", () => {
    const parts = knownCitations(splitCitations("A [1] B [7]"), new Set([1]));
    expect(parts.filter((p) => p.kind === "cite")).toEqual([{ kind: "cite", n: 1 }]);
    expect(parts.some((p) => p.kind === "text" && p.text === "[7]")).toBe(true);
  });

  it("describes active filters", () => {
    expect(describeFilters({ make: "FORD", model: "F-150", year_from: 2020, year_to: 2023, components: ["Brakes"] })).toBe(
      "FORD F-150 · 2020–2023 · Brakes",
    );
    expect(describeFilters({})).toBe("");
  });
});
