/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "Inter",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "Roboto",
          "sans-serif",
        ],
      },
      colors: {
        brand: {
          50:  "#f0f6ff",
          100: "#dbe7ff",
          200: "#bcd3ff",
          500: "#2563eb",
          600: "#1d4ed8",
          700: "#1e3a5f",
          800: "#172a47",
          900: "#0f1c30",
        },
      },
    },
  },
  plugins: [],
};
