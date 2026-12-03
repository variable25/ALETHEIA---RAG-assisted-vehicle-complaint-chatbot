import axe from "axe-core";
import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { Bars, Donut, Sparkline } from "@/components/charts";

async function serious(container: HTMLElement) {
  const result = await axe.run(container, { rules: { "color-contrast": { enabled: false }, region: { enabled: false } } });
  return result.violations.filter((v) => v.impact === "serious" || v.impact === "critical").map((v) => v.id);
}
afterEach(cleanup);

describe("NFR-USE-02 charts have accessible names", () => {
  it("NFR_USE_02 the donut is one named image and its sectors are hidden from assistive tech", async () => {
    const { container, getByRole } = render(
      <Donut caption="Records read" centre="181,958" data={[{ label: "Inserted", value: 0 }, { label: "Unchanged", value: 179439 }, { label: "Rejected", value: 2519 }]} />,
    );
    expect(getByRole("img", { name: /Records read: Inserted 0, Unchanged 179439, Rejected 2519/ })).toBeInTheDocument();
    expect(container.querySelector("svg")?.closest("[aria-hidden='true']")).not.toBeNull();
    expect(await serious(container)).toEqual([]);
  });

  it("NFR_USE_02 an empty donut and a sparkline pass axe too", async () => {
    const { container } = render(
      <div>
        <Donut caption="Read" centre="0" data={[{ label: "A", value: 0 }]} />
        <Sparkline label="Records per run" values={[1, 3, 2]} />
        <Bars data={[{ label: "Parse", value: 3 }]} />
      </div>,
    );
    expect(await serious(container)).toEqual([]);
  });
});
