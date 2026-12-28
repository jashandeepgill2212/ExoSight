import React from "react";
import { ShieldAlert } from "lucide-react";

const STACK = [
  { group: "Data & Astronomy", items: "Python 3.11, Lightkurve, Astropy, NumPy, Pandas, SciPy" },
  { group: "Deep Learning & ML", items: "PyTorch (ExoplanetCNN1D), Scikit-learn" },
  { group: "3D & Visualization", items: "Three.js (Custom GLSL Shaders), Recharts, Matplotlib, Plotly" },
  { group: "Inference API", items: "FastAPI, Uvicorn, Pydantic, pytest, httpx" },
  { group: "Web Platform", items: "Next.js (App Router), React, TypeScript, Tailwind CSS, Lucide React" },
];

export default function AboutPage() {
  return (
    <div className="relative max-w-4xl space-y-8">
      <div
        aria-hidden="true"
        className="planet-horizon-accent pointer-events-none absolute -right-28 -top-12 -z-10 h-96 w-96 rounded-full blur-2xl"
      />

      <header className="space-y-3">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-cosmos-cyan">
          About ExoSight
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Independent Space-Science AI Platform
        </h1>
        <p className="text-sm leading-relaxed text-slate-300 sm:text-base">
          ExoSight pairs cinematic planetary visualization with disciplined, reproducible machine
          learning for screening authentic NASA Kepler DR25 transit-like light-curve windows.
        </p>
      </header>

      <section className="sci-card space-y-3 p-6 sm:p-7">
        <h2 className="text-base font-semibold text-white">Scientific Objectives</h2>
        <p className="text-sm leading-relaxed text-slate-300">
          Demonstrate a transparent, end-to-end transit-screening pipeline covering NASA
          Exoplanet Archive KOI catalogue verification, Kepler DR25 light-curve ingestion,
          leakage-free preprocessing, PyTorch 1D CNN training benchmarked against a classical
          baseline, a validated FastAPI CPU inference service, and an interactive mission-control
          web experience.
        </p>
      </section>

      <section className="sci-card space-y-3 p-6 sm:p-7">
        <h2 className="text-base font-semibold text-white">Technology Stack</h2>
        <div className="divide-y divide-white/[0.06] text-sm">
          {STACK.map((row) => (
            <div
              key={row.group}
              className="flex flex-col gap-1 py-3 sm:flex-row sm:items-center sm:justify-between"
            >
              <span className="font-medium text-slate-100">{row.group}</span>
              <span className="text-slate-400 sm:text-right">{row.items}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="sci-card space-y-3 p-6 sm:p-7">
        <h2 className="text-base font-semibold text-white">
          Limitations &amp; Responsible-Use Statement
        </h2>
        <ul className="list-disc space-y-2.5 pl-5 text-sm leading-relaxed text-slate-300">
          <li>
            <strong>Screening only:</strong> Predictions are automated similarity scores trained
            on historical NASA KOI labels. They do <strong>not</strong> independently confirm or
            disprove an exoplanet.
          </li>
          <li>
            <strong>Small pilot cohort:</strong> Trained on 69 Kepler targets, validated on 15,
            and evaluated on 15 held-out stars. Confidence intervals are wide and should be
            interpreted cautiously.
          </li>
          <li>
            <strong>Single-transit noise:</strong> Individual windows of shallow planets have
            lower signal-to-noise ratio than full phase-folded light curves.
          </li>
          <li>
            <strong>Preprocessed input scope:</strong> The inference API scores validated{" "}
            <code className="font-mono text-xs">(2 × 101)</code> windows and does not accept raw
            Kepler FITS uploads.
          </li>
          <li>
            <strong>Binary label scope:</strong> NASA <code className="font-mono text-xs">CANDIDATE</code>{" "}
            objects are excluded from training and evaluation.
          </li>
        </ul>
      </section>

      <section className="flex items-start gap-3 rounded-2xl border border-cosmos-amber/30 bg-cosmos-amber/[0.07] p-5 text-sm text-amber-100 backdrop-blur-md">
        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-cosmos-amber" aria-hidden="true" />
        <p className="text-xs leading-relaxed text-amber-100/90 sm:text-sm">
          <strong className="text-amber-200">Data Attribution:</strong> Authentic observations
          and catalogue labels are sourced from the NASA Exoplanet Archive (KOI cumulative table)
          and the Mikulski Archive for Space Telescopes (MAST) / STScI Kepler DR25 Open Data
          archive. ExoSight operates independently with no affiliated organizations or external
          endorsements implied.
        </p>
      </section>
    </div>
  );
}
