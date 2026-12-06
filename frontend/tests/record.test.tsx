import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { RecordBody } from "@/components/sources";
import type { RecordView } from "@/lib/types";

const record: RecordView = {
  id: "recall:23V456000",
  type: "recall",
  source_id: "23V456000",
  title: "Seat belt may not latch",
  vehicles: [{ make: "TESLA", model: "MODEL 3", model_year: 2022 }],
  components: [{ component: "Seat belts", component_raw: "SEAT BELTS" }],
  body_text: "Intro text. The seat belt may not latch properly. Closing text.",
  recall: { defect_summary: "Belt latch defect", remedy: "Replace the buckle" },
  nhtsa_url: "https://www.nhtsa.gov/recalls?nhtsaId=23V456000",
  provenance: { source: "NHTSA", retrieved_at: "2026-11-30T00:00:00Z" },
};
afterEach(cleanup);

describe("FR-UI-05 record view", () => {
  it("FR_UI_05 highlights the cited passage and says which citation it is", () => {
    // The passage is marked where it stands in the remedy text, not repeated in a separate block.
    const withRemedy = { ...record, recall: { ...record.recall, remedy: record.body_text } };
    render(<RecordBody record={withRemedy} offsets={[12, 49]} citedN={1} />);
    expect(screen.getByText("The seat belt may not latch properly.")).toBeInTheDocument();
    expect(screen.getByText("The seat belt may not latch properly.").tagName).toBe("MARK");
    expect(screen.getByText("Cited as [1] in the answer")).toBeInTheDocument();
  });

  it("FR_UI_05 has no separate cited-passage block and drops sentences with a removed contact", () => {
    const text = "Dealers fix it. Owners may call Ford at [removed]. Free of charge.";
    const withContact = { ...record, body_text: text, recall: { ...record.recall, remedy: "Dealers fix it. Free of charge." } };
    render(<RecordBody record={withContact} offsets={[0, text.length]} citedN={2} />);
    expect(screen.queryByText("CITED PASSAGE")).toBeNull();
    expect(screen.queryByText(/\[removed\]/)).toBeNull();
    expect(screen.getByText("Cited as [2] in the answer")).toBeInTheDocument();
  });

  it("FR_UI_05 shows provenance and a link to nhtsa.gov", () => {
    render(<RecordBody record={record} />);
    expect(screen.getByText(/NHTSA/, { selector: "p" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /nhtsa\.gov/i })).toHaveAttribute("href", record.nhtsa_url);
  });

  it("FR_UI_05 ignores offsets outside the body text instead of crashing", () => {
    render(<RecordBody record={record} offsets={[10, 9999]} />);
    expect(screen.queryByText(/Cited as/)).toBeNull();
  });
});
