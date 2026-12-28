import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        space: {
          950: "#03060d",
          900: "#070d1a",
          850: "#0b1324",
          800: "#101b32",
          700: "#1b2b4a",
          600: "#283e66",
        },
        cosmos: {
          cyan: "#38bdf8",
          blue: "#60a5fa",
          indigo: "#818cf8",
          violet: "#a78bfa",
          emerald: "#34d399",
          amber: "#fbbf24",
          rose: "#fb7185",
        },
      },
      fontFamily: {
        sans: ["Segoe UI", "system-ui", "-apple-system", "Roboto", "sans-serif"],
        mono: ["Cascadia Code", "Consolas", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      keyframes: {
        transitDrift: {
          "0%": { transform: "translateX(-96px)" },
          "50%": { transform: "translateX(96px)" },
          "100%": { transform: "translateX(-96px)" },
        },
        starPulse: {
          "0%, 100%": { opacity: "0.7" },
          "50%": { opacity: "1" },
        },
      },
      animation: {
        transit: "transitDrift 11s ease-in-out infinite",
        "star-pulse": "starPulse 6s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};

export default config;
