import React from "react";

/**
 * High-craft CSS/SVG fallback displayed while Three.js loads, when WebGL is
 * unavailable/lost, or when reduced motion keeps the scene lightweight.
 */
export function ExoplanetFallback({
  className = "",
  label = "Atmospheric exoplanet visual",
}: {
  className?: string;
  label?: string;
}) {
  return (
    <div
      role="img"
      aria-label={label}
      className={`relative flex h-full w-full items-center justify-center overflow-hidden ${className}`}
    >
      {/* Ambient nebula haze */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            "radial-gradient(circle at 62% 38%, rgba(56,189,248,0.22), transparent 46%), radial-gradient(circle at 38% 66%, rgba(129,140,248,0.18), transparent 50%)",
        }}
      />

      {/* Tilted orbital ellipse */}
      <svg
        viewBox="0 0 420 420"
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 h-full w-full"
      >
        <defs>
          <radialGradient id="fallbackStar" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#fff7ed" stopOpacity="1" />
            <stop offset="28%" stopColor="#fde68a" stopOpacity="0.85" />
            <stop offset="65%" stopColor="#38bdf8" stopOpacity="0.16" />
            <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
          </radialGradient>
        </defs>
        <circle cx="326" cy="108" r="56" fill="url(#fallbackStar)" />
        <ellipse
          cx="210"
          cy="214"
          rx="186"
          ry="44"
          transform="rotate(-14 210 214)"
          fill="none"
          stroke="rgba(125,211,252,0.28)"
          strokeWidth="1.2"
          strokeDasharray="6 6"
        />
        <ellipse
          cx="210"
          cy="214"
          rx="168"
          ry="34"
          transform="rotate(-14 210 214)"
          fill="none"
          stroke="rgba(167,139,250,0.22)"
          strokeWidth="1"
        />
      </svg>

      {/* Atmospheric outer halo */}
      <div
        aria-hidden="true"
        className="relative h-[66%] w-[66%] max-h-[340px] max-w-[340px] rounded-full"
        style={{
          background:
            "radial-gradient(circle at 68% 30%, #38bdf8 0%, #1d4ed8 26%, #0f172a 58%, #02050c 84%)",
          boxShadow:
            "inset -26px -22px 60px rgba(2,5,12,0.96), inset 14px 10px 34px rgba(125,211,252,0.52), 0 0 65px rgba(56,189,248,0.26), 0 0 110px rgba(129,140,248,0.14)",
        }}
      >
        {/* Subtle stylized cloud bands */}
        <div
          className="absolute inset-0 rounded-full opacity-40"
          style={{
            background:
              "repeating-linear-gradient(12deg, transparent 0%, transparent 11%, rgba(186,230,253,0.16) 15%, transparent 21%), radial-gradient(circle at 74% 26%, rgba(254,243,199,0.28), transparent 45%)",
          }}
        />
        {/* Crisp crescent rim highlight */}
        <div
          className="absolute inset-0 rounded-full"
          style={{
            background:
              "radial-gradient(circle at 26% 72%, rgba(2,5,12,0.92) 38%, transparent 66%)",
          }}
        />
      </div>
    </div>
  );
}
