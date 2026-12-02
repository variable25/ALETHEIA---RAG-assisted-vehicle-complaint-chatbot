import "@testing-library/jest-dom/vitest";

// jsdom has no matchMedia or scrollIntoView; the chat page uses both. Wide screen by default.
if (typeof window !== "undefined") {
  window.matchMedia ??= ((query: string) => ({
    matches: true,
    media: query,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
  })) as unknown as typeof window.matchMedia;
  Element.prototype.scrollIntoView ??= () => undefined;
  globalThis.ResizeObserver ??= class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}
