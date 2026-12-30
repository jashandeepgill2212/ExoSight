import React from "react";
import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, CheckCircle2, Database, Orbit, Telescope, XCircle } from "lucide-react";
import artifacts from "@/data/project_artifacts.json";
import { MetricCard } from "@/components/MetricCard";
import { OverviewCharts } from "@/components/OverviewCharts";

export const metadata: Metadata = {
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/overview",
  },
};

const fmt = (n: number) => n.toLocaleString("en-US");

export default function OverviewPage() {
  const { koi_summary, lightcurve_summary, preprocessing_summary } = artifacts;
  const counts = koi_summary.class_distribution.counts;
  const pcts = koi_summary.class_distribution.percentages;

  const archiveData = [
    {
      label: "FALSE POSITIVE",
      count: counts["FALSE POSITIVE"],
      share: pcts["FALSE POSITIVE"],
      color: "#fb7185",
    },
    {
      label: "CONFIRMED",
      count: counts.CONFIRMED,
      share: pcts.CONFIRMED,
      color: "#34d399",
    },
    {
      label: "CANDIDATE",
      count: counts.CANDIDATE,
      share: pcts.CANDIDATE,
      color: "#fbbf24",
    },
  ];

  const splitData = (["train", "val", "test"] as const).map((key) => ({
    split: key.charAt(0).toUpperCase() + key.slice(1),
    confirmed: preprocessing_summary.splits[key].windows_confirmed,
    falsePositive: preprocessing_summary.splits[key].windows_false_positive,
  }));

  return (
    <div className="relative space-y-10">
      {/* Subtle planetary horizon crescent accent */}
      <div
        aria-hidden="true"
        className="planet-horizon-accent pointer-events-none absolute -right-24 -top-16 -z-10 h-96 w-96 rounded-full blur-2xl"
      />

      <header className="space-y-3">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-cosmos-cyan">
          Observatory Dataset Overview
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          NASA Kepler Archive &amp; Corpus Intelligence
        </h1>
        <p className="max-w-3xl text-sm leading-relaxed text-slate-300 sm:text-base">
          An interactive profile of the authentic NASA Exoplanet Archive KOI cumulative
          catalogue and the Kepler DR25 light-curve corpus behind ExoSight&apos;s binary
          transit screening model.
        </p>
      </header>

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="KOI Archive Records"
          value={fmt(koi_summary.row_count)}
          sublabel={`${fmt(koi_summary.unique_kepid)} unique host stars`}
          accent="text-cosmos-cyan"
          icon={<Database className="h-4 w-4" aria-hidden="true" />}
        />
        <MetricCard
          label="DR25 Quarter Files"
          value={fmt(lightcurve_summary.total_quarter_observations)}
          sublabel={`${lightcurve_summary.targets_downloaded} pilot targets · ${lightcurve_summary.raw_fits_storage_mb} MB FITS`}
          accent="text-cosmos-violet"
          icon={<Telescope className="h-4 w-4" aria-hidden="true" />}
        />
        <MetricCard
          label="Valid Flux Cadences"
          value={`${(lightcurve_summary.total_valid_flux_points / 1e6).toFixed(2)}M`}
          sublabel={`Native ${lightcurve_summary.time_format}`}
          accent="text-cosmos-emerald"
          icon={<Orbit className="h-4 w-4" aria-hidden="true" />}
        />
        <MetricCard
          label="Multi-KOI Host Stars"
          value={fmt(koi_summary.multi_koi_stars)}
          sublabel={`Up to ${koi_summary.max_kois_per_star} KOIs per star (grouped split)`}
        />
      </section>

      <OverviewCharts archiveData={archiveData} splitData={splitData} />

      <section className="sci-card space-y-4 p-6 sm:p-8">
        <div className="flex items-center gap-2.5">
          <Telescope className="h-5 w-5 text-cosmos-cyan" aria-hidden="true" />
          <h2 className="text-lg font-semibold text-white">
            NASA Kepler Mission &amp; Transit Photometry
          </h2>
        </div>
        <div className="grid grid-cols-1 gap-6 text-sm leading-relaxed text-slate-300 md:grid-cols-2">
          <p>
            From 2009 to 2013, NASA&apos;s <strong>Kepler Space Telescope</strong> observed more
            than 150,000 stars in the Cygnus–Lyra field at ~29.4-minute long cadence. Repeating
            brightness dips can reveal planets crossing their host star&apos;s disk—or
            astrophysical impostors such as eclipsing binary stars.
          </p>
          <p>
            The <strong>Kepler Objects of Interest (KOI)</strong> cumulative catalogue records
            orbital period, transit epoch (
            <code className="font-mono text-xs text-cosmos-cyan">BKJD = BJD − 2454833.0</code>
            ), duration, depth, and official NASA dispositions. ExoSight preserves native BKJD
            timestamps so every extracted window centers cleanly on its ephemeris.
          </p>
        </div>
      </section>

      <section className="space-y-4">
        <div className="space-y-1">
          <h2 className="text-xl font-semibold tracking-tight text-white">
            Archival Label Categories
          </h2>
          <p className="text-sm text-slate-400">
            NASA KOI labels represent historical catalogue dispositions—distinct from live CNN
            screening scores.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="sci-card space-y-3 border-t-2 border-t-cosmos-emerald p-6">
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs font-semibold text-cosmos-emerald">
                CONFIRMED · Label 1
              </span>
              <CheckCircle2 className="h-4 w-4 text-cosmos-emerald" aria-hidden="true" />
            </div>
            <p className="font-mono text-3xl font-bold tabular-nums text-white">
              {fmt(counts.CONFIRMED)}
            </p>
            <p className="text-xs text-slate-400">
              {pcts.CONFIRMED}% of archive ·{" "}
              <strong className="text-slate-200">
                {fmt(preprocessing_summary.total_windows_confirmed)}
              </strong>{" "}
              pilot windows across 50 unique stars.
            </p>
            <p className="text-xs leading-relaxed text-slate-300">
              Verified exoplanets confirmed through follow-up observations or statistical
              validation.
            </p>
          </div>

          <div className="sci-card space-y-3 border-t-2 border-t-cosmos-rose p-6">
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs font-semibold text-cosmos-rose">
                FALSE POSITIVE · Label 0
              </span>
              <XCircle className="h-4 w-4 text-cosmos-rose" aria-hidden="true" />
            </div>
            <p className="font-mono text-3xl font-bold tabular-nums text-white">
              {fmt(counts["FALSE POSITIVE"])}
            </p>
            <p className="text-xs text-slate-400">
              {pcts["FALSE POSITIVE"]}% of archive ·{" "}
              <strong className="text-slate-200">
                {fmt(preprocessing_summary.total_windows_false_positive)}
              </strong>{" "}
              pilot windows across 49 usable stars.
            </p>
            <p className="text-xs leading-relaxed text-slate-300">
              Rejected KOI signals caused by eclipsing binaries, background blends, or
              systematic artifacts.
            </p>
          </div>

          <div className="sci-card space-y-3 border-t-2 border-t-cosmos-amber p-6">
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs font-semibold text-cosmos-amber">
                CANDIDATE · Excluded
              </span>
              <Orbit className="h-4 w-4 text-cosmos-amber" aria-hidden="true" />
            </div>
            <p className="font-mono text-3xl font-bold tabular-nums text-white">
              {fmt(counts.CANDIDATE)}
            </p>
            <p className="text-xs text-slate-400">
              {pcts.CANDIDATE}% of archive · <strong className="text-cosmos-amber">0</strong>{" "}
              rows in binary training or evaluation.
            </p>
            <p className="text-xs leading-relaxed text-slate-300">
              Unconfirmed transit-like signals strictly excluded from binary supervision to
              prevent ambiguous labels.
            </p>
          </div>
        </div>
      </section>

      <div className="flex flex-wrap gap-3">
        <Link href="/predict" className="sci-btn-primary">
          Launch Prediction Workspace
          <ArrowRight className="h-4 w-4" aria-hidden="true" />
        </Link>
        <Link href="/performance" className="sci-btn-secondary">
          View Mission Benchmarks
        </Link>
      </div>
    </div>
  );
}
