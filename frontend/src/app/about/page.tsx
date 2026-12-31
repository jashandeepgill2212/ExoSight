import React from "react";
import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight, ArrowUpRight, ShieldAlert } from "lucide-react";

export const metadata: Metadata = {
  title: "About | ExoSight",
  description:
    "Architecture, scientific disclosures, verified research cohorts, limitations, and source links for ExoSight—an independent NASA Kepler DR25 transit-screening platform.",
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/about",
  },
};

const RESEARCH_STACK = [
  {
    group: "Core & Astronomy",
    items: "Python 3.11, Lightkurve, Astropy, NumPy, Pandas, SciPy",
  },
  {
    group: "Modeling & Analysis",
    items: "PyTorch, Scikit-learn, Matplotlib",
  },
  {
    group: "Local Verification",
    items: "pytest, httpx",
  },
];

const PRODUCTION_STACK = [
  {
    group: "Frontend Application",
    items: "Next.js 15 (App Router), React, TypeScript, Tailwind CSS, Three.js (custom GLSL shaders), Recharts, Lucide React",
  },
  {
    group: "Backend & Inference",
    items: "FastAPI, Uvicorn, Pydantic, PyTorch ExoplanetCNN1D (43,681 params, input (2, 101))",
  },
  {
    group: "CPU Runtime & Lockfile",
    items: "torch==2.16.0+cpu installed separately alongside locked requirements-deploy.lock.txt",
  },
  {
    group: "Hosting & Automation",
    items: "Vercel Hobby (frontend), Render Free CPU (backend), GitHub Actions CI, CodeQL",
  },
];

const EXPLORE_LINKS = [
  {
    href: "/showcase",
    title: "Portfolio Showcase",
    desc: "Visual walkthrough featuring architecture, separate cohorts, gallery, videos, and 20-slide deck.",
  },
  {
    href: "/predict",
    title: "Prediction Console & Sample Library",
    desc: "Upload a (2 × 101) CSV or download 10 authentic V3 DR25 samples for live screening.",
  },
  {
    href: "/methodology",
    title: "Scientific Methodology",
    desc: "Inspect light-curve cleaning, BKJD window extraction, leakage checks, and CNN layers.",
  },
  {
    href: "/performance",
    title: "V1 Pilot Performance",
    desc: "Review frozen V1 target- and window-level metrics, confusion matrices, and 95% CIs.",
  },
  {
    href: "/models",
    title: "Model Comparison Lab",
    desc: "Compare frozen Track A and Track B five-seed CNN vs. Logistic Regression evaluations.",
  },
  {
    href: "/explorer",
    title: "Candidate Explorer",
    desc: "Search and filter the 9,564 frozen NASA KOI cumulative catalogue rows with provenance.",
  },
  {
    href: "/reports",
    title: "Scientific Reports",
    desc: "View print-ready HTML/SVG evaluation reports with embedded methodology disclosures.",
  },
];

export default function AboutPage() {
  return (
    <div className="relative mx-auto max-w-4xl space-y-8">
      <div
        aria-hidden="true"
        className="planet-horizon-accent pointer-events-none absolute -right-28 -top-12 -z-10 h-96 w-96 rounded-full blur-2xl"
      />

      <div className="space-y-3">
        <p className="font-mono text-xs font-semibold uppercase tracking-[0.2em] text-cosmos-cyan">
          About ExoSight
        </p>
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
          Independent Space-Science AI Platform
        </h1>
        <p className="text-sm leading-relaxed text-slate-300 sm:text-base">
          ExoSight is an independent research and portfolio platform pairing planetary
          visualization with reproducible machine learning to screen authentic NASA Kepler DR25
          transit-like light-curve windows.
        </p>
      </div>

      <section className="sci-card space-y-3 p-6 sm:p-7">
        <h2 className="text-base font-semibold text-white">Scientific Objectives</h2>
        <p className="text-sm leading-relaxed text-slate-300">
          Demonstrate a transparent, end-to-end transit-screening pipeline covering NASA
          Exoplanet Archive KOI catalogue verification, Kepler DR25 light-curve ingestion,
          leakage-free preprocessing, PyTorch 1D CNN training benchmarked against a classical
          baseline, a hardened FastAPI CPU inference service, and an interactive web platform.
        </p>
      </section>

      <section className="sci-card space-y-5 p-6 sm:p-7">
        <div className="space-y-1.5">
          <h2 className="text-base font-semibold text-white">Research Cohorts &amp; Evaluation</h2>
          <p className="text-xs leading-relaxed text-slate-300 sm:text-sm">
            Each cohort below is reported separately and must <strong>not</strong> be combined.
            Headline metrics are target-level evaluations at fixed threshold{" "}
            <code className="font-mono text-xs text-cosmos-cyan">0.50</code>, not proof of
            generalization across all Kepler targets or other missions.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="sci-card-subtle flex flex-col gap-3 p-4">
            <div className="space-y-1">
              <p className="font-mono text-[11px] font-semibold uppercase tracking-wider text-cosmos-cyan">
                V1 Pilot · Frozen Model
              </p>
              <p className="text-xs leading-relaxed text-slate-300">
                99 usable unique stars (69 train / 15 validation / 15 test; zero{" "}
                <code className="font-mono">kepid</code> overlap). Best checkpoint epoch:{" "}
                <span className="font-mono text-white">56</span>.
              </p>
            </div>
            <dl className="mt-auto space-y-1.5 border-t border-white/[0.06] pt-3 text-xs">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-300">Target-level accuracy (n=15)</dt>
                <dd className="font-mono tabular-nums text-white">73.33%</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-300">Target-level ROC-AUC</dt>
                <dd className="font-mono tabular-nums text-white">0.7321</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-300">Target-level PR-AUC</dt>
                <dd className="font-mono tabular-nums text-white">0.6321</dd>
              </div>
            </dl>
          </div>

          <div className="sci-card-subtle flex flex-col gap-3 p-4">
            <div className="space-y-1">
              <p className="font-mono text-[11px] font-semibold uppercase tracking-wider text-cosmos-violet">
                Track B v2
              </p>
              <p className="text-xs leading-relaxed text-slate-300">
                299 usable targets with 45 held-out test targets and 20 saved Track B model
                checkpoints.
              </p>
            </div>
            <p className="mt-auto border-t border-white/[0.06] pt-3 text-xs leading-relaxed text-slate-300">
              See the{" "}
              <Link
                href="/models"
                className="text-cosmos-cyan underline decoration-cosmos-cyan/40 underline-offset-2 transition hover:text-sky-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
              >
                Model Comparison Lab
              </Link>{" "}
              for Track B&apos;s separate five-seed comparisons and protocol notes.
            </p>
          </div>

          <div className="sci-card-subtle flex flex-col gap-3 p-4">
            <div className="space-y-1">
              <p className="font-mono text-[11px] font-semibold uppercase tracking-wider text-amber-300">
                V3 Independent Holdout
              </p>
              <p className="text-xs leading-relaxed text-slate-300">
                50 independent targets (25 <code className="font-mono">CONFIRMED</code>, 25{" "}
                <code className="font-mono">FALSE POSITIVE</code> cumulative KOI labels), 1,155
                correlated windows. Evaluated with the <strong>frozen V1 checkpoint</strong> — no
                V3 retraining.
              </p>
            </div>
            <dl className="mt-auto space-y-1.5 border-t border-white/[0.06] pt-3 text-xs">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-300">Target-level accuracy (n=50)</dt>
                <dd className="font-mono tabular-nums text-white">64.00%</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-300">Target-level ROC-AUC</dt>
                <dd className="font-mono tabular-nums text-white">0.6624</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-300">Target-level PR-AUC</dt>
                <dd className="font-mono tabular-nums text-white">0.6802</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-300">Target-level F1</dt>
                <dd className="font-mono tabular-nums text-white">0.7097</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-300">Target-level Brier</dt>
                <dd className="font-mono tabular-nums text-white">0.2517</dd>
              </div>
            </dl>
          </div>
        </div>
      </section>

      <section className="sci-card space-y-6 p-6 sm:p-7">
        <h2 className="text-base font-semibold text-white">Technology Stack</h2>

        <div className="space-y-2.5">
          <div className="space-y-1">
            <h3 className="font-mono text-xs font-semibold uppercase tracking-wider text-cosmos-cyan">
              Production Application &amp; Deployment
            </h3>
            <p className="text-xs leading-relaxed text-slate-300">
              Only the locked runtime dependencies and CPU-only PyTorch wheel are installed on
              Render Free. Free-tier hosting may experience cold starts after inactivity and
              limited compute and memory resources.
            </p>
          </div>
          <div className="divide-y divide-white/[0.06] text-sm">
            {PRODUCTION_STACK.map((row) => (
              <div
                key={row.group}
                className="flex flex-col gap-1 py-3 sm:flex-row sm:items-start sm:justify-between sm:gap-6"
              >
                <span className="shrink-0 font-medium text-slate-100">{row.group}</span>
                <span className="text-slate-300 sm:text-right">{row.items}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-2.5 border-t border-white/[0.06] pt-5">
          <div className="space-y-1">
            <h3 className="font-mono text-xs font-semibold uppercase tracking-wider text-slate-300">
              Offline Research &amp; Testing
            </h3>
            <p className="text-xs leading-relaxed text-slate-300">
              Used locally for data acquisition, preprocessing, training, evaluation, and test
              verification. These heavier packages are not all installed in the production Render
              environment.
            </p>
          </div>
          <div className="divide-y divide-white/[0.06] text-sm">
            {RESEARCH_STACK.map((row) => (
              <div
                key={row.group}
                className="flex flex-col gap-1 py-3 sm:flex-row sm:items-start sm:justify-between sm:gap-6"
              >
                <span className="shrink-0 font-medium text-slate-100">{row.group}</span>
                <span className="text-slate-300 sm:text-right">{row.items}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="sci-card space-y-3 p-6 sm:p-7">
        <h2 className="text-base font-semibold text-white">
          Scientific Disclosures &amp; Limitations
        </h2>
        <ul className="list-disc space-y-2.5 pl-5 text-sm leading-relaxed text-slate-300">
          <li>
            <strong>Archival labels vs. model outputs:</strong> NASA KOI dispositions are
            archival catalogue labels, while ExoSight probabilities are independent model
            outputs. These are not interchangeable, and neither establishes the physical existence
            or absence of an exoplanet.
          </li>
          <li>
            <strong>Screening only:</strong> A positive score does <strong>not</strong> confirm
            an exoplanet, and a negative score does <strong>not</strong> prove that no planet
            exists. External astrophysical confirmation is outside the scope of this model.
          </li>
          <li>
            <strong>Generalization limits:</strong> The model is not independently validated
            across every Kepler target, and results must not be generalized to other missions
            without independent validation.
          </li>
          <li>
            <strong>V3 label provenance caveat:</strong> V3 labels use the cumulative NASA KOI{" "}
            <code className="font-mono text-xs text-slate-100">koi_disposition</code>. Agreement
            with DR25 Robovetter dispositions has not been independently verified (
            <code className="font-mono text-xs text-slate-100">
              unverified_cumulative_vs_dr25
            </code>
            ). V3 should therefore be interpreted as an independent holdout evaluation against
            those cumulative archival labels, not as a definitive DR25 Robovetter validation.
          </li>
          <li>
            <strong>Target-level vs. window-level metrics:</strong> Multiple transit windows may
            originate from the same target star. Windows from one target are correlated and must
            not be treated as independent stars (for example, V3&apos;s 1,155 windows represent 50
            targets, not 1,155 independent targets). Target-level aggregation is the primary unit
            for target-level performance reporting, cluster/grouped bootstrap methods are used
            where reported to account for target grouping, and small target cohorts produce wide
            confidence intervals.
          </li>
          <li>
            <strong>Single-transit noise:</strong> Individual windows of shallow planets have
            lower signal-to-noise ratio than full phase-folded light curves.
          </li>
          <li>
            <strong>Preprocessed input &amp; binary label scope:</strong> The inference API
            scores validated <code className="font-mono text-xs text-slate-100">(2 × 101)</code>{" "}
            windows and does not accept raw Kepler FITS uploads. NASA{" "}
            <code className="font-mono text-xs text-slate-100">CANDIDATE</code> objects are
            excluded from binary training and evaluation.
          </li>
        </ul>
      </section>

      <section className="sci-card space-y-5 p-6 sm:p-7">
        <div className="space-y-1.5">
          <h2 className="text-base font-semibold text-white">Explore the Platform</h2>
          <p className="text-xs leading-relaxed text-slate-300 sm:text-sm">
            Navigate directly to ExoSight&apos;s interactive tools, evaluations, source code, and
            security documentation.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {EXPLORE_LINKS.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              className="sci-card-subtle group flex flex-col justify-between gap-2 p-4 transition hover:border-cosmos-cyan/40 focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
            >
              <div className="space-y-1">
                <span className="flex items-center justify-between gap-2 text-sm font-semibold text-white group-hover:text-cosmos-cyan">
                  {item.title}
                  <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-cosmos-cyan" aria-hidden="true" />
                </span>
                <p className="text-xs leading-relaxed text-slate-300">{item.desc}</p>
              </div>
            </Link>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-3 border-t border-white/[0.06] pt-4 text-xs">
          <a
            href="https://github.com/jashandeepgill2212/ExoSight"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3.5 py-2 font-medium text-slate-100 transition hover:border-cosmos-cyan/45 hover:text-cosmos-cyan focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
          >
            GitHub Repository
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
          <a
            href="https://github.com/jashandeepgill2212/ExoSight/security/policy"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3.5 py-2 font-medium text-slate-100 transition hover:border-cosmos-cyan/45 hover:text-cosmos-cyan focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
          >
            Security Policy
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
          </a>
        </div>

        <p className="text-xs leading-relaxed text-slate-300">
          <strong className="text-slate-100">Licensing:</strong> Original ExoSight source code is
          released under the MIT License. NASA/STScI scientific data and third-party assets are{" "}
          <strong>not</strong> relicensed by the project&apos;s MIT License—users should respect
          the original source and applicable data terms.
        </p>
      </section>

      <section className="flex items-start gap-3 rounded-2xl border border-cosmos-amber/30 bg-cosmos-amber/[0.07] p-5 text-sm text-amber-100 backdrop-blur-md">
        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-cosmos-amber" aria-hidden="true" />
        <p className="text-xs leading-relaxed text-amber-100/90 sm:text-sm">
          <strong className="text-amber-200">Data Attribution:</strong> Authentic observations
          and catalogue labels are sourced from the NASA Exoplanet Archive (KOI cumulative table)
          and the Mikulski Archive for Space Telescopes (MAST) / STScI Kepler DR25 Open Data
          archive. ExoSight operates independently with no NASA endorsement or external
          affiliation implied.
        </p>
      </section>
    </div>
  );
}
