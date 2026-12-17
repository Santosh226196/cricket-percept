import type { Config } from "tailwindcss";

/**
 * The palette mirrors `src/cricketvision/viz/charts.py`, so a chart rendered
 * server-side into a PNG and the same chart drawn live in the dashboard look
 * like the same product rather than two different ones.
 */
const config: Config = {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        ground: {
          DEFAULT: "#0f172a",
          soft: "#111d33",
          card: "#16233d",
          line: "#1e293b",
        },
        pitch: {
          DEFAULT: "#38bdf8",
          dim: "#0ea5e9",
        },
        ball: "#fbbf24",
        bat: "#34d399",
        alert: "#f87171",
        estimate: "#f59e0b",
      },
      fontFamily: {
        sans: ["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
        mono: ["ui-monospace", "SFMono-Regular", "Consolas", "monospace"],
      },
      keyframes: {
        "fade-in": {
          from: { opacity: "0", transform: "translateY(4px)" },
          to: { opacity: "1", transform: "translateY(0)" },
        },
        "pulse-soft": {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.55" },
        },
      },
      animation: {
        "fade-in": "fade-in 0.28s ease-out",
        "pulse-soft": "pulse-soft 1.8s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};

export default config;
