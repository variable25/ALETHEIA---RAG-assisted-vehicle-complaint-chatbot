import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Composer } from "@/components/composer";

vi.mock("@/lib/api", () => ({ getFilters: vi.fn().mockResolvedValue({ makes: [{ value: "FORD", label: "FORD", count: 3 }] }) }));

const noop = () => undefined;
function setup(props: Partial<React.ComponentProps<typeof Composer>> = {}) {
  const onSend = vi.fn();
  render(<Composer filters={{}} onFiltersChange={noop} streaming={false} onSend={onSend} onStop={noop} wide {...props} />);
  return { onSend, box: screen.getByRole("textbox") };
}
afterEach(cleanup);
beforeEach(() => vi.clearAllMocks());

describe("FR-UI-02 composer", () => {
  it("FR_UI_02 Enter sends and Shift+Enter does not", () => {
    const { onSend, box } = setup();
    fireEvent.change(box, { target: { value: "hello" } });
    fireEvent.keyDown(box, { key: "Enter", shiftKey: true });
    expect(onSend).not.toHaveBeenCalled();
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onSend).toHaveBeenCalledWith("hello");
  });

  it("FR_UI_02 the counter appears from 800 characters and blocks sending above 1000", () => {
    const { onSend, box } = setup();
    fireEvent.change(box, { target: { value: "a".repeat(799) } });
    expect(screen.queryByText(/ \/ 1000/)).toBeNull();
    fireEvent.change(box, { target: { value: "a".repeat(800) } });
    expect(screen.getByText("800 / 1000")).toBeInTheDocument();
    fireEvent.change(box, { target: { value: "a".repeat(1001) } });
    expect(screen.getByText("1001 / 1000")).toHaveClass("text-brick");
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onSend).not.toHaveBeenCalled();
  });

  it("FR_UI_02 does not send an empty or whitespace question", () => {
    const { onSend, box } = setup();
    fireEvent.change(box, { target: { value: "   " } });
    fireEvent.keyDown(box, { key: "Enter" });
    expect(onSend).not.toHaveBeenCalled();
  });

  it("FR_UI_02 Send becomes Stop while streaming", () => {
    const onStop = vi.fn();
    setup({ streaming: true, onStop });
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(onStop).toHaveBeenCalled();
  });

  it("FR_UI_06 active filters show as removable chips", () => {
    const onFiltersChange = vi.fn();
    setup({ filters: { make: "FORD", model: "F-150", year_from: 2020, year_to: 2023 }, onFiltersChange });
    expect(screen.getByText("FORD F-150")).toBeInTheDocument();
    expect(screen.getByText("2020–2023")).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole("button").find((b) => b.getAttribute("aria-label")?.endsWith("FORD F-150"))!);
    expect(onFiltersChange).toHaveBeenCalledWith({ year_from: 2020, year_to: 2023, make: undefined, model: undefined });
  });

  it("FR_UI_06 the filter button opens a searchable make list with counts", async () => {
    setup();
    fireEvent.click(screen.getByRole("button", { name: "Filter" }));
    expect(await screen.findByText("FORD")).toBeInTheDocument();
    expect(screen.getByText("3")).toBeInTheDocument();
    expect(screen.getByPlaceholderText(/Search make/)).toBeInTheDocument();
  });
  it("NFR_USE_02 the outer composer box shows the focus ring, not the inner textarea", () => {
    const { box } = setup();
    expect(box.className).toContain("focus-visible:outline-none");
    const outer = screen.getByTestId("composer-box");
    expect(outer.className).toContain("focus-within:outline");
    expect(outer.className).toContain("focus-within:outline-terracotta");
    expect(outer.contains(box)).toBe(true);
  });
});
