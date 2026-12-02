import { describe, expect, it } from "vitest";
import de from "../messages/de.json";
import en from "../messages/en.json";
import { translate } from "@/lib/i18n";

describe("FR-LANG-04 UI strings", () => {
  it("has the same keys in English and German", () => {
    expect(Object.keys(de).sort()).toEqual(Object.keys(en).sort());
  });

  it("fills placeholders and falls back to the key", () => {
    expect(translate("en", "chat.sourcesToggle", { n: 3 })).toBe("Sources · 3");
    expect(translate("de", "chat.sourcesToggle", { n: 3 })).toBe("Quellen · 3");
    expect(translate("en", "does.not.exist")).toBe("does.not.exist");
  });
});
