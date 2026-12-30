import React from "react";
import type { Metadata } from "next";
import { CheckCircle2, Cpu, Layers, ShieldCheck, Telescope } from "lucide-react";
import artifacts from "@/data/project_artifacts.json";
import { ChartFigure } from "@/components/ChartFigure";

export const metadata: Metadata = {
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/methodology",
  },
};

const fmt = (n: number) => n.toLocaleString("en-US");

export default function MethodologyPage() {
  const { koi_summary, lightcurve_summary, preprocessing_summary, model_config } = artifacts;
  const ct = preprocessing_summary.cleaning_totals;
  const cfg = preprocessing_summary.config;
  const lc = preprocessing_summary.leakage_check;

  const stages = [
    {
      n: "01",
      title: "Data Acquisition",
      body: `${fmt(koi_summary.row_count)} NASA KOI rows + ${fmt(lightcurve_summary.total_quarter_observations)} DR25 long-cadence FITS files via STScI/MAST.`,
      icon: Telescope,
    },
    {
      n: "02",
      title: "Scientific Cleaning",
      body: `${fmt(ct.clean_cadences)} clean cadences (${((ct.clean_cadences / ct.raw_cadences) * 100).toFixed(2)}%) using asymmetric MAD clipping preserving transit dips.`,
      icon: ShieldCheck,
    },
    {
      n: "03",
      title: "Window Extraction",
      body: `${fmt(preprocessing_summary.total_extracted_windows)} gap-free (2 × 101) windows centered on BKJD ephemeris t₀ + n·P.`,
      icon: Layers,
    },
    {
      n: "04",
      title: "Training & Eval",
      body: `${fmt(model_config.parameter_counts.total)}-param 1D CNN selected on validation loss with target-grouped test isolation.`,
      icon: Cpu,
    },
  ];

  return (
    <div className="relative space-y-8 sm:space-y-10">
      <div
        aria-hidden="true"
        className="planet-horizon-accent pointer-events-none absolute -right-24 -top-12 -z-10 h-96 w-96 rounded-full blur-2xl"
      />

      <header className="space-y-3">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-cosmos-cyan">
          Scientific Methodology
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Pipeline, Transit Extraction &amp; CNN Architecture
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300">
          Every figure below comes directly from saved archive verification, preprocessing, and
          training reports. Original NASA observations remain unmodified on disk.
        </p>
      </header>

      {/* Animated Processing Pipeline */}
      <section className="sci-card space-y-5 p-6 sm:p-7">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-white">
            Animated Data-Processing Pipeline
          </h2>
          <span className="font-mono text-[11px] text-cosmos-cyan">
            Leakage-free · BKJD consistent
          </span>
        </div>

        <div className="grid grid-cols-1 items-stretch gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
          {stages.map(({ n, title, body, icon: Icon }) => (
            <div key={n} className="sci-card-subtle flex min-w-0 flex-col gap-2.5 p-4 sm:p-5">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs font-semibold text-cosmos-cyan">{n}</span>
                <Icon className="h-4 w-4 text-cosmos-violet" aria-hidden="true" />
              </div>
              <h3 className="text-[15px] font-semibold text-white sm:text-sm">{title}</h3>
              <p className="text-[13px] leading-relaxed text-slate-300/90 sm:text-xs sm:text-slate-400">{body}</p>
            </div>
          ))}
        </div>

        {/* Directional flow connector */}
        <svg viewBox="0 0 800 24" aria-hidden="true" className="hidden h-6 w-full lg:block">
          <line
            x1="40"
            y1="12"
            x2="760"
            y2="12"
            stroke="rgba(56,189,248,0.45)"
            strokeWidth="2"
            strokeDasharray="6 6"
            className="pipeline-flow-line"
          />
          <circle cx="100" cy="12" r="4" fill="#38bdf8" />
          <circle cx="300" cy="12" r="4" fill="#60a5fa" />
          <circle cx="500" cy="12" r="4" fill="#818cf8" />
          <circle cx="700" cy="12" r="4" fill="#a78bfa" />
        </svg>
      </section>

      {/* Transit-Window Extraction Illustration */}
      <section className="sci-card space-y-4 p-6 sm:p-7">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-white">
              Transit-Window Extraction Schematic (BKJD)
            </h2>
            <p className="text-xs text-slate-400">
              Illustrative diagram showing how a continuous light curve is sliced at predicted
              midpoints t_n = koi_time0bk + n × koi_period and resampled onto 101 bins.
            </p>
          </div>
          <span className="font-mono text-[11px] text-slate-400">
            Half-width: {cfg.window_half_width_durations} × T_dur (cap 0.48 × P)
          </span>
        </div>

        <div className="overflow-x-auto rounded-xl border border-white/[0.06] bg-black/40">
          <svg
            viewBox="0 0 820 155"
            role="img"
            aria-label="Schematic illustrating transit-centered window extraction around predicted BKJD midpoints"
            className="block h-auto w-full min-w-[560px] p-2 sm:min-w-0"
          >
          {/* Baseline */}
          <line x1="20" y1="54" x2="800" y2="54" stroke="rgba(148,163,184,0.22)" strokeDasharray="4 4" />
          {/* Highlighted extraction window */}
          <rect
            x="295"
            y="18"
            width="230"
            height="92"
            rx="10"
            fill="rgba(56,189,248,0.10)"
            stroke="rgba(56,189,248,0.55)"
            strokeWidth="1.5"
            strokeDasharray="5 4"
          />
          {/* Continuous schematic flux with two periodic dips */}
          <path
            d="M 20 54 L 110 54 C 122 54, 126 86, 138 86 L 164 86 C 176 86, 180 54, 192 54 L 365 54 C 378 54, 382 88, 395 88 L 425 88 C 438 88, 442 54, 455 54 L 630 54 C 642 54, 646 86, 658 86 L 684 86 C 696 86, 700 54, 712 54 L 800 54"
            fill="none"
            stroke="#38bdf8"
            strokeWidth="2.4"
            strokeLinecap="round"
          />
          {/* Center tick */}
          <line x1="410" y1="18" x2="410" y2="112" stroke="#fbbf24" strokeDasharray="3 3" strokeWidth="1.3" />
          <text x="151" y="106" fill="#94a3b8" fontSize="10" textAnchor="middle" fontFamily="monospace">
            tₙ₋₁
          </text>
          <text x="410" y="128" fill="#fbbf24" fontSize="11" textAnchor="middle" fontFamily="monospace">
            tₙ (bin 50 · center 0.0)
          </text>
          <text x="671" y="106" fill="#94a3b8" fontSize="10" textAnchor="middle" fontFamily="monospace">
            tₙ₊₁
          </text>
          <text x="285" y="34" fill="#7dd3fc" fontSize="10" textAnchor="end" fontFamily="monospace">
            bin 0 (−half_width)
          </text>
          <text x="535" y="34" fill="#7dd3fc" fontSize="10" textAnchor="start" fontFamily="monospace">
            bin 100 (+half_width)
          </text>
          <text x="410" y="146" fill="#94a3b8" fontSize="10" textAnchor="middle" fontFamily="monospace">
            Resampled to fixed L = 101 strictly inside gap-free intervals (no gap &gt; {cfg.max_internal_gap_days} d)
          </text>
          </svg>
        </div>
      </section>

      {/* Cleaning + Extraction Details */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="sci-card min-w-0 space-y-4 p-5 sm:p-6">
          <h2 className="text-base font-semibold text-white">
            Scientific Light-Curve Cleaning
          </h2>
          <ul className="space-y-2.5 text-[13px] text-slate-300 sm:text-xs">
            <li className="flex items-start justify-between gap-3 border-b border-white/[0.05] pb-2">
              <span className="min-w-0">Raw cadences inspected</span>
              <span className="shrink-0 font-mono tabular-nums text-white">{fmt(ct.raw_cadences)}</span>
            </li>
            <li className="flex items-start justify-between gap-3 border-b border-white/[0.05] pb-2">
              <span className="min-w-0">Non-finite flux removed</span>
              <span className="shrink-0 font-mono tabular-nums text-white">{fmt(ct.removed_nonfinite_flux)}</span>
            </li>
            <li className="flex items-start justify-between gap-3 border-b border-white/[0.05] pb-2">
              <span className="min-w-0">Non-finite / non-positive time or flux</span>
              <span className="shrink-0 font-mono tabular-nums text-white">
                {fmt(ct.removed_nonfinite_time + ct.removed_nonpositive_flux)}
              </span>
            </li>
            <li className="flex items-start justify-between gap-3 border-b border-white/[0.05] pb-2">
              <span className="min-w-0">Quality bitmask ({cfg.quality_bitmask_value})</span>
              <span className="shrink-0 font-mono tabular-nums text-white">{ct.removed_quality_flag} additional</span>
            </li>
            <li className="flex items-start justify-between gap-3 border-b border-white/[0.05] pb-2">
              <span className="min-w-0">Positive spikes (&gt; med + {cfg.positive_outlier_sigma}σ<sub>MAD</sub>)</span>
              <span className="shrink-0 font-mono tabular-nums text-white">{fmt(ct.removed_positive_outliers)}</span>
            </li>
            <li className="flex items-start justify-between gap-3">
              <span className="min-w-0">Isolated single-cadence downward glitches</span>
              <span className="shrink-0 font-mono tabular-nums text-white">{ct.removed_isolated_negative_glitches}</span>
            </li>
          </ul>
        </section>

        <section className="sci-card min-w-0 space-y-4 p-5 sm:p-6">
          <h2 className="text-base font-semibold text-white">
            Dual-Channel Representation &amp; Leakage Control
          </h2>
          <div className="space-y-2.5 text-[13px] sm:text-xs">
            <div className="sci-card-subtle min-w-0 border-l-2 border-l-cosmos-cyan p-3.5">
              <p className="break-all font-mono text-[11px] font-semibold text-cosmos-cyan sm:break-normal sm:text-xs">
                Channel 0 · ch0_shape_normalized_flux
              </p>
              <p className="mt-1 leading-relaxed text-slate-300">
                Out-of-transit baseline near 0.0, dip scaled toward −1.0 using{" "}
                <code className="break-words">max(|p05_in_transit|, 3σ_MAD, 1e-6)</code> (clipped to <code>[−3, 3]</code>).
              </p>
            </div>
            <div className="sci-card-subtle min-w-0 border-l-2 border-l-cosmos-violet p-3.5">
              <p className="break-all font-mono text-[11px] font-semibold text-cosmos-violet sm:break-normal sm:text-xs">
                Channel 1 · ch1_signed_log_relative_flux
              </p>
              <p className="mt-1 leading-relaxed text-slate-300">
                <code className="break-words">sign(r) × log1p(|r| × 10⁴) / 10.0</code>, preserving depth scale from small
                planets to deep eclipsing binaries.
              </p>
            </div>
          </div>
          <p className="text-xs text-slate-400">
            Rejected target:{" "}
            <strong className="text-slate-200">
              {preprocessing_summary.rejected_targets[0]?.kepoi_name}
            </strong>{" "}
            (KIC {preprocessing_summary.rejected_targets[0]?.kepid}) — duration spans 39.5% of
            its orbital period, leaving no clean baseline.
          </p>
          <div className="flex items-center gap-2 rounded-xl border border-cosmos-emerald/35 bg-cosmos-emerald/10 px-3.5 py-2.5 text-xs text-emerald-100">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-cosmos-emerald" aria-hidden="true" />
            <span>
              <strong>Leakage check {lc.passed ? "PASS" : "FAIL"}:</strong> train∩val=
              {lc.train_val_kepid_overlap}, train∩test={lc.train_test_kepid_overlap}, val∩test=
              {lc.val_test_kepid_overlap}
            </span>
          </div>
        </section>
      </div>

      {/* 1D CNN Architecture Visualization */}
      <section className="sci-card space-y-4 p-6 sm:p-7">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold text-white">
              {model_config.architecture} Architecture Visualization
            </h2>
            <p className="text-xs text-slate-400">
              Optimizer: {model_config.training.optimizer} (lr={model_config.training.learning_rate}) ·
              Loss: {model_config.training.loss} · Early stopping patience:{" "}
              {model_config.training.early_stopping_patience} · CPU training:{" "}
              {model_config.training.training_duration_seconds}s
            </p>
          </div>
          <span className="font-mono text-xs text-cosmos-cyan">
            {fmt(model_config.parameter_counts.total)} parameters
          </span>
        </div>

        <ol className="grid grid-cols-2 gap-3 lg:grid-cols-5">
          {model_config.layers.map((layer, idx) => (
            <li
              key={layer}
              className="sci-card-subtle min-w-0 space-y-2 p-3.5 last:col-span-2 sm:p-4 lg:last:col-span-1"
            >
              <span className="inline-flex h-6 w-6 items-center justify-center rounded-lg bg-gradient-to-br from-sky-400/20 to-violet-500/20 font-mono text-[11px] font-bold text-cosmos-cyan">
                L{idx + 1}
              </span>
              <p className="break-words font-mono text-[10.5px] leading-relaxed text-slate-200 sm:text-[11px]">
                {layer}
              </p>
            </li>
          ))}
        </ol>
      </section>

      {/* Preprocessing & Dataset Figures */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-white">
          Dataset &amp; Preprocessing Diagnostic Figures
        </h2>
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2 md:gap-6">
          <ChartFigure
            src="/charts/dataset_analysis/class_distribution.png"
            alt="NASA Kepler KOI catalogue class distribution"
            title="KOI Catalogue Class Distribution"
            caption="Authentic NASA Exoplanet Archive cumulative table (N = 9,564)."
          />
          <ChartFigure
            src="/charts/preprocessing/split_class_distribution.png"
            alt="Target-grouped train, validation, and test split distribution"
            title="Target-Grouped Split Distribution"
            caption="Zero Kepler target overlap across train (69), val (15), and test (15) stars."
          />
          <ChartFigure
            src="/charts/preprocessing/raw_vs_cleaned_lightcurve.png"
            alt="Raw versus cleaned Kepler light curve showing removed positive spikes"
            title="Raw vs. Cleaned Light Curve"
            caption="Asymmetric outlier removal strips upward spikes while preserving periodic transits."
          />
          <ChartFigure
            src="/charts/preprocessing/raw_vs_normalized_flux.png"
            alt="Cleaned flux versus local out-of-transit normalized flux"
            title="Local Out-of-Transit Normalization"
            caption="Single confirmed transit window (K00776.01) centered at 0.0 hr in BKJD."
          />
          <ChartFigure
            src="/charts/preprocessing/example_confirmed_windows.png"
            alt="Six example preprocessed confirmed transit windows"
            title="Example CONFIRMED Windows"
            caption="Six distinct confirmed host stars from the training split (L = 101)."
          />
          <ChartFigure
            src="/charts/preprocessing/example_false_positive_windows.png"
            alt="Six example preprocessed false positive windows"
            title="Example FALSE POSITIVE Windows"
            caption="Six distinct false-positive stars illustrating sharp V-shaped eclipses."
          />
        </div>
      </section>
    </div>
  );
}
