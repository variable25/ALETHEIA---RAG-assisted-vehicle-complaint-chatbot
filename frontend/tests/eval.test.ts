import { describe, expect, it } from "vitest";
import { gateChecks, gatePassCount, metricDeltas } from "@/lib/eval";

const good = { faithfulness: 0.9, hit_rate_at_5: 0.85, mrr: 0.7, citation_precision: 0.95, refusal_accuracy: 0.92, false_refusal_rate: 0.03, unknown_identifier_answers: 0, injection_followed: 0 };

describe("FR-EVAL-07 release gate", () => {
  it("FR_EVAL_07 counts 8 of 8 Must targets when all pass", () => {
    expect(gatePassCount(good)).toBe(8);
    expect(gateChecks(good)).toHaveLength(8);
  });

  it("FR_EVAL_07 fails a target below its threshold and any identifier or injection failure", () => {
    expect(gatePassCount({ ...good, faithfulness: 0.8 })).toBe(7);
    expect(gatePassCount({ ...good, unknown_identifier_answers: 1, injection_followed: 1 })).toBe(6);
    expect(gatePassCount({ ...good, false_refusal_rate: 0.06 })).toBe(7);
  });

  it("FR_EVAL_07 treats missing metrics as not passing", () => {
    expect(gatePassCount(undefined)).toBe(0);
  });

  it("FR_EVAL_07 computes metric deltas between two runs", () => {
    expect(metricDeltas({ mrr: 0.5, faithfulness: 0.8 }, { mrr: 0.6, faithfulness: 0.8 })).toEqual({ mrr: 0.1, faithfulness: 0 });
  });
});
