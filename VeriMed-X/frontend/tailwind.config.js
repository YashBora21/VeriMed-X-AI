/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "Inter",
          "Inter Display",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "Roboto",
          "sans-serif",
        ],
        mono: [
          "Geist Mono",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Monaco",
          "Consolas",
          "monospace",
        ],
      },
      colors: {
        bg:         "var(--bg)",
        surface:    "var(--surface)",
        surface2:   "var(--surface-2)",
        chip:       "var(--chip-bg)",
        line:       "var(--border)",
        lineStrong: "var(--border-strong)",
        fg:         "var(--text)",
        fgStrong:   "var(--text-strong)",
        muted:      "var(--text-muted)",
        accent:     "var(--accent)",
        success:    "var(--success)",
        warn:       "var(--warn)",
        danger:     "var(--danger)",
      },
    },
  },
  plugins: [],
};
