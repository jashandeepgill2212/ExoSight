import React from "react";

/**
 * Lightweight, accessible SVG schematic illustrating the exoplanet transit method.
 * Strictly conceptual — displays no synthetic scientific observations or fake metrics.
 */
export function StarfieldHeroVisual() {
  return (
    <div className="sci-card relative overflow-hidden p-5 sm:p-6">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -right-16 -top-16 h-56 w-56 rounded-full bg-cosmos-cyan/10 blur-3xl"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -bottom-20 -left-16 h-56 w-56 rounded-full bg-cosmos-violet/10 blur-3xl"
      />

      <div className="relative flex items-center justify-between border-b border-white/[0.06] pb-3">
        <span className="font-mono text-[11px] uppercase tracking-wider text-cosmos-cyan">
          Transit Method Schematic
        </span>
        <span className="font-mono text-[11px] text-slate-500">Illustrative diagram</span>
      </div>

      <svg
        viewBox="0 0 360 215"
        role="img"
        aria-label="Conceptual diagram of a planet transiting a host star and producing a periodic brightness dip"
        className="relative mt-4 h-auto w-full"
      >
        <defs>
          <radialGradient id="starGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#fef3c7" stopOpacity="1" />
            <stop offset="38%" stopColor="#fbbf24" stopOpacity="0.9" />
            <stop offset="68%" stopColor="#f59e0b" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#38bdf8" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="curveGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.45" />
            <stop offset="50%" stopColor="#38bdf8" stopOpacity="1" />
            <stop offset="100%" stopColor="#a78bfa" stopOpacity="0.65" />
          </linearGradient>
        </defs>

        {/* Subtle background stars */}
        <circle cx="32" cy="24" r="1.1" fill="#e2e8f0" opacity="0.6" />
        <circle cx="76" cy="52" r="0.9" fill="#bae6fd" opacity="0.5" />
        <circle cx="312" cy="28" r="1.2" fill="#c4b5fd" opacity="0.6" />
        <circle cx="288" cy="74" r="0.9" fill="#e2e8f0" opacity="0.45" />
        <circle cx="48" cy="96" r="1.0" fill="#cbd5e1" opacity="0.4" />
        <circle cx="332" cy="92" r="1.0" fill="#38bdf8" opacity="0.5" />

        {/* Orbital path */}
        <ellipse
          cx="180"
          cy="68"
          rx="145"
          ry="18"
          fill="none"
          stroke="rgba(148,163,184,0.28)"
          strokeDasharray="4 4"
        />

        {/* Host star */}
        <circle cx="180" cy="68" r="54" fill="url(#starGlow)" className="animate-star-pulse motion-reduce:animate-none" />
        <circle cx="180" cy="68" r="30" fill="#fde68a" opacity="0.92" />

        {/* Transiting planet */}
        <g className="animate-transit motion-reduce:animate-none">
          <circle cx="180" cy="74" r="7.5" fill="#070d1a" stroke="#38bdf8" strokeWidth="1.2" />
        </g>

        {/* Schematic transit light curve underneath */}
        <line x1="28" y1="150" x2="332" y2="150" stroke="rgba(148,163,184,0.18)" strokeDasharray="3 3" />
        <path
          d="M 28 150 L 136 150 C 148 150, 152 184, 162 184 L 198 184 C 208 184, 212 150, 224 150 L 332 150"
          fill="none"
          stroke="url(#curveGrad)"
          strokeWidth="2.6"
          strokeLinecap="round"
        />
        <circle cx="180" cy="184" r="3.5" fill="#38bdf8" />
        <line x1="180" y1="108" x2="180" y2="178" stroke="rgba(56,189,248,0.28)" strokeDasharray="2 3" />

        <text x="28" y="205" fill="#94a3b8" fontSize="9.5" fontFamily="monospace">
          Normalized flux
        </text>
        <text x="180" y="205" fill="#38bdf8" fontSize="9.5" textAnchor="middle" fontFamily="monospace">
          t₀ + n·P (BKJD)
        </text>
        <text x="332" y="205" fill="#94a3b8" fontSize="9.5" textAnchor="end" fontFamily="monospace">
          Time →
        </text>
      </svg>

      <div className="relative mt-2 grid grid-cols-3 gap-2 border-t border-white/[0.06] pt-3 text-center">
        <div>
          <p className="font-mono text-xs font-semibold text-slate-100">U-shape</p>
          <p className="text-[10px] text-slate-400">Planetary profile</p>
        </div>
        <div>
          <p className="font-mono text-xs font-semibold text-slate-100">V-shape</p>
          <p className="text-[10px] text-slate-400">Typical eclipse</p>
        </div>
        <div>
          <p className="font-mono text-xs font-semibold text-cosmos-cyan">2 × 101</p>
          <p className="text-[10px] text-slate-400">CNN input tensor</p>
        </div>
      </div>
    </div>
  );
}
