/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "Space Grotesk",
          "Inter",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "Roboto",
          "sans-serif",
        ],
        mono: [
          "Space Grotesk",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Monaco",
          "Consolas",
          "monospace",
        ],
      },
      colors: {
        kinetic: {
          bg:      "#09090B",
          fg:      "#FAFAFA",
          muted:   "#27272A",
          mutedFg: "#A1A1AA",
          accent:  "#DFE104",
          border:  "#3F3F46",
        },
        brand: {
          50:  "#fefce8",
          100: "#fef9c3",
          200: "#fef08a",
          500: "#DFE104",
          600: "#DFE104",
          700: "#b8ba03",
          800: "#27272A",
          900: "#09090B",
        },
      },
    },
  },
  plugins: [],
};
