import type { Config } from "tailwindcss";

// Tokens from docs/design/design-spec.md section 1 (Direction D, Warm Archive).
const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#F6F3EF",
        surface: "#FFFDFB",
        sand: "#EDE7E1",
        line: "#E2DAD2",
        ink: "#2B1F1C",
        cocoa: "#5C4742",
        slate: "#6B5A53",
        muted: "#72625A",
        terracotta: "#8D5B4C",
        "terracotta-tint": "#F3E7E2",
        oxblood: "#5A2A27",
        "oxblood-tint": "#F2E4E1",
        sage: "#4F6B4A",
        "sage-tint": "#E7EDE3",
        brick: "#A23B2C",
        "brick-tint": "#F7E3DE",
        ochre: "#875D18",
        "ochre-tint": "#F5ECD9",
        clay: "#C99A86",
        mushroom: "#A5978B",
        taupe: "#C4BBAF",
      },
      fontFamily: {
        serif: ["var(--font-serif)", "Georgia", "serif"],
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      borderRadius: { card: "16px", answer: "14px", composer: "22px", tile: "20px", login: "28px" },
      boxShadow: {
        soft: "0 10px 28px rgba(92, 71, 66, 0.08)",
        login: "0 24px 60px rgba(92, 71, 66, 0.12)",
      },
    },
  },
  plugins: [],
};
export default config;
