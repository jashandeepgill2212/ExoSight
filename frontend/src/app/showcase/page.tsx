import React from "react";
import type { Metadata } from "next";
import Link from "next/link";
import {
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  Download,
  ExternalLink,
  FileText,
  Orbit,
  Presentation,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Telescope,
} from "lucide-react";
import {
  EXPLAINER_VIDEOS,
  GALLERY_ITEMS,
  PROJECT_LINKS,
  SEPARATE_COHORTS,
  STACK_PRODUCTION,
  STACK_RESEARCH,
} from "@/data/showcase_data";
import { ShowcaseSectionHeader } from "@/components/showcase/ShowcaseSectionHeader";
import { ShowcaseArchitecture } from "@/components/showcase/ShowcaseArchitecture";
import { ShowcaseGallery } from "@/components/showcase/ShowcaseGallery";
import { ShowcaseMediaCard } from "@/components/showcase/ShowcaseMediaCard";
import { ExoplanetHeroCanvas } from "@/components/ExoplanetHeroCanvas";

export const metadata: Metadata = {
  title: "ExoSight Portfolio Showcase | Exoplanet Detection",
  description:
    "Explore ExoSight's end-to-end NASA Kepler DR25 transit-screening architecture, verified V1/Track B/V3 results, live screenshots, explainer videos, and 20-slide technical presentation.",
  alternates: {
    canonical: "https://exo-sight-mu.vercel.app/showcase",
  },
  openGraph: {
    type: "website",
    siteName: "ExoSight",
    title: "ExoSight Portfolio Showcase | Exoplanet Detection",
    description:
      "Verified scientific ML portfolio showcase: NASA Kepler DR25 light curves, PyTorch ExoplanetCNN1D, live FastAPI + Next.js platform, videos, and presentation.",
    url: "https://exo-sight-mu.vercel.app/showcase",
  },
  twitter: {
    card: "summary_large_image",
    title: "ExoSight Portfolio Showcase | Exoplanet Detection",
    description:
      "Explore ExoSight's architecture, verified cohort results, live captures, explainer videos, and 20-slide presentation.",
  },
};

const OVERVIEW_PILLARS = [
  {
    title: "Transit Photometry",
    desc: "When an orbiting planet passes in front of its host star, it blocks a small fraction of starlight, creating a temporary dip in brightness inside a stellar light curve.",
    icon: Telescope,
  },
  {
    title: "Light-Curve Complexity",
    desc: "Shallow transit signals sit alongside stellar variability, instrumental gaps, cosmic-ray outliers, and noise across millions of Kepler cadences.",
    icon: BarChart3,
  },
  {
    title: "False-Positive Reality",
    desc: "Eclipsing binaries and background blends mimic transit dips. In the frozen KOI catalogue, 4,839 FALSE POSITIVE rows outnumber 2,748 CONFIRMED rows.",
    icon: ShieldAlert,
  },
  {
    title: "Purpose of ExoSight",
    desc: "Automate consistent screening of preprocessed (2 × 101) transit windows so human reviewers and downstream vetting workflows can prioritize inspection transparently.",
    icon: Sparkles,
  },
] as const;

const RESOURCE_CARDS = [
  {
    label: "Live Web Application",
    title: "ExoSight Dashboard",
    desc: "Deployed on Vercel Hobby with 14 App Router routes and live Render Free CPU telemetry.",
    href: PROJECT_LINKS.website,
    cta: "Open Website",
    accent: "border-cosmos-emerald/35 hover:border-cosmos-emerald/60",
    tagColor: "text-cosmos-emerald",
  },
  {
    label: "Source Repository",
    title: "GitHub — ExoSight",
    desc: "MIT-licensed source code, CI workflow, frozen evaluation reports, and reproducible scripts.",
    href: PROJECT_LINKS.github,
    cta: "View Repository",
    accent: "border-cosmos-cyan/35 hover:border-cosmos-cyan/60",
    tagColor: "text-cosmos-cyan",
  },
  {
    label: "Published Milestone",
    title: "Release v1.0.0",
    desc: "Annotated public milestone tag referencing the verified ExoSight production baseline.",
    href: PROJECT_LINKS.release,
    cta: "Inspect Release",
    accent: "border-cosmos-violet/35 hover:border-cosmos-violet/60",
    tagColor: "text-cosmos-violet",
  },
  {
    label: "Responsible Disclosure",
    title: "Security Policy",
    desc: "Defense-in-depth controls, scope boundaries, and private vulnerability reporting instructions.",
    href: PROJECT_LINKS.securityPolicy,
    cta: "Read Policy",
    accent: "border-cosmos-amber/35 hover:border-cosmos-amber/60",
    tagColor: "text-cosmos-amber",
  },
] as const;

export default function ShowcasePage() {
  return (
    <div className="relative space-y-16 sm:space-y-20">
      {/* SECTION 1 — HERO */}
      <section
        id="hero"
        aria-labelledby="showcase-hero-heading"
        className="relative grid grid-cols-1 items-center gap-8 pt-2 lg:grid-cols-12 lg:gap-6 lg:pt-4"
      >
        <div
          aria-hidden="true"
          className="planet-horizon-accent pointer-events-none absolute -right-24 -top-16 -z-10 h-96 w-96 rounded-full blur-3xl"
        />

        <div className="space-y-6 lg:col-span-7">
          <div className="flex flex-wrap items-center gap-2">
            <span className="sci-badge border-cosmos-cyan/35 bg-cosmos-cyan/10 text-sky-200">
              Portfolio Showcase · v1.0.0
            </span>
            <span className="sci-badge border-cosmos-violet/35 bg-cosmos-violet/10 text-violet-200">
              NASA Kepler DR25
            </span>
            <span className="sci-badge border-cosmos-emerald/35 bg-cosmos-emerald/10 text-emerald-200">
              PyTorch 1D CNN
            </span>
          </div>

          <div className="space-y-3">
            <h1
              id="showcase-hero-heading"
              className="text-4xl font-bold leading-[1.06] tracking-tight text-white sm:text-5xl lg:text-[3.5rem]"
            >
              ExoSight
            </h1>
            <p className="text-xl font-semibold leading-snug text-gradient sm:text-2xl">
              Intelligent Exoplanet Detection and Classification Using Deep Learning
            </p>
            <p className="max-w-2xl text-sm leading-relaxed text-slate-300 sm:text-base">
              An independent, end-to-end scientific AI platform combining authentic NASA
              Kepler DR25 light curves, leakage-free preprocessing, a compact PyTorch 1D
              Convolutional Neural Network (ExoplanetCNN1D), a hardened FastAPI CPU
              inference service, and an interactive Next.js 15 web dashboard designed for
              transparent transit-signal screening.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <Link href="/predict" className="sci-btn-primary">
              <Orbit className="h-4 w-4" aria-hidden="true" />
              Explore Live Project
            </Link>
            <a
              href={PROJECT_LINKS.github}
              target="_blank"
              rel="noopener noreferrer"
              className="sci-btn-secondary"
            >
              View GitHub
              <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
            </a>
            <a
              href="#results"
              className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.12] px-4 py-2.5 text-sm font-medium text-slate-300 transition hover:border-cosmos-cyan/40 hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
            >
              Explore Results
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
          </div>

          <nav
            aria-label="Showcase sections"
            className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-white/[0.08] pt-4 text-xs font-medium text-slate-400"
          >
            {[
              ["#overview", "Overview"],
              ["#architecture", "Architecture"],
              ["#results", "Scientific Results"],
              ["#gallery", "Gallery"],
              ["#videos", "Videos"],
              ["#presentation", "Presentation"],
              ["#responsibility", "Responsibility"],
            ].map(([href, label]) => (
              <a
                key={href}
                href={href}
                className="transition hover:text-cosmos-cyan focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
              >
                {label}
              </a>
            ))}
          </nav>
        </div>

        <div className="relative lg:col-span-5">
          <ExoplanetHeroCanvas className="h-[250px] sm:h-[340px] lg:h-[390px]" />
          <p className="mt-1 text-center font-mono text-[10px] uppercase tracking-widest text-slate-400">
            Procedural 3D Exoplanet · Interactive GLSL Visual
          </p>
        </div>
      </section>

      {/* SECTION 2 — PROJECT OVERVIEW */}
      <section id="overview" aria-labelledby="overview-heading" className="space-y-6 scroll-mt-24">
        <ShowcaseSectionHeader
          id="overview-heading"
          eyebrow="01 · Scientific Motivation"
          title="Project Overview"
          description="Screening astronomical time-series data requires balancing subtle signal sensitivity with strict scientific honesty."
        />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {OVERVIEW_PILLARS.map(({ title, desc, icon: Icon }) => (
            <article key={title} className="sci-card-hover space-y-3 p-5">
              <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-cosmos-cyan/30 bg-cosmos-cyan/10 text-cosmos-cyan">
                <Icon className="h-5 w-5" aria-hidden="true" />
              </span>
              <h3 className="text-sm font-semibold text-white">{title}</h3>
              <p className="text-xs leading-relaxed text-slate-300">{desc}</p>
            </article>
          ))}
        </div>
      </section>

      {/* SECTION 3 — LIVE PROJECT */}
      <section id="live" aria-labelledby="live-heading" className="space-y-6 scroll-mt-24">
        <ShowcaseSectionHeader
          id="live-heading"
          eyebrow="02 · Deployed Application"
          title="Live Project"
          description="Inspect the running ExoSight platform deployed on Vercel Hobby with its FastAPI CPU backend hosted on Render Free."
        />
        <div className="sci-card grid grid-cols-1 items-center gap-6 overflow-hidden p-5 sm:p-7 lg:grid-cols-12">
          <div className="overflow-hidden rounded-xl border border-cosmos-cyan/30 bg-[#040914] p-2 lg:col-span-7">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src="/showcase/exosight-homepage.png"
              alt="Authentic screenshot of the live ExoSight homepage displaying the 3D exoplanet hero and telemetry cards"
              loading="lazy"
              decoding="async"
              className="block h-auto w-full rounded-lg object-contain"
            />
          </div>
          <div className="space-y-4 lg:col-span-5">
            <span className="sci-badge border-cosmos-emerald/35 bg-cosmos-emerald/10 text-emerald-200">
              Free-Tier Public Deployment
            </span>
            <h3 className="text-xl font-semibold text-white">
              Interactive Transit Screening Console
            </h3>
            <p className="text-sm leading-relaxed text-slate-300">
              Browse 9,564 frozen NASA KOI entries, submit validated{" "}
              <code className="font-mono text-xs text-cosmos-cyan">(2 × 101)</code> CSV
              windows, download 10 authentic V3 Kepler samples, and inspect model attribution
              and five-seed uncertainty summaries.
            </p>
            <div className="flex flex-wrap gap-3 pt-1">
              <a
                href={PROJECT_LINKS.website}
                target="_blank"
                rel="noopener noreferrer"
                className="sci-btn-primary"
              >
                Open Live Application
                <ExternalLink className="h-4 w-4" aria-hidden="true" />
              </a>
            </div>
            <p className="font-mono text-[11px] leading-relaxed text-slate-400">
              URL: {PROJECT_LINKS.website}
              <br />
              Note: Render Free sleeps after inactivity; initial API requests may take ~30 s
              to wake. No uptime SLA is claimed.
            </p>
          </div>
        </div>
      </section>

      {/* SECTION 4 — TECHNOLOGY STACK */}
      <section id="stack" aria-labelledby="stack-heading" className="space-y-6 scroll-mt-24">
        <ShowcaseSectionHeader
          id="stack-heading"
          eyebrow="03 · Verified Engineering Stack"
          title="Technology Stack"
          description="Production serving dependencies are strictly separated from heavier offline astronomy and evaluation tooling."
        />
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <article className="sci-card space-y-4 p-6">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-mono text-xs font-semibold uppercase tracking-wider text-cosmos-emerald">
                Production Runtime
              </h3>
              <span className="sci-badge border-cosmos-emerald/30 bg-cosmos-emerald/10 text-emerald-200">
                Deployed
              </span>
            </div>
            <div className="divide-y divide-white/[0.06] text-sm">
              {STACK_PRODUCTION.map((row) => (
                <div
                  key={row.group}
                  className="flex flex-col gap-1 py-3 sm:flex-row sm:items-start sm:justify-between sm:gap-6"
                >
                  <span className="shrink-0 font-medium text-slate-100">{row.group}</span>
                  <span className="text-xs leading-relaxed text-slate-300 sm:text-right sm:text-sm">
                    {row.items}
                  </span>
                </div>
              ))}
            </div>
          </article>

          <article className="sci-card space-y-4 p-6">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-mono text-xs font-semibold uppercase tracking-wider text-cosmos-amber">
                Offline Research &amp; Dev Tools
              </h3>
              <span className="sci-badge border-cosmos-amber/30 bg-cosmos-amber/10 text-amber-200">
                Excluded from Prod
              </span>
            </div>
            <div className="divide-y divide-white/[0.06] text-sm">
              {STACK_RESEARCH.map((row) => (
                <div
                  key={row.group}
                  className="flex flex-col gap-1 py-3 sm:flex-row sm:items-start sm:justify-between sm:gap-6"
                >
                  <span className="shrink-0 font-medium text-slate-100">{row.group}</span>
                  <span className="text-xs leading-relaxed text-slate-300 sm:text-right sm:text-sm">
                    {row.items}
                  </span>
                </div>
              ))}
            </div>
          </article>
        </div>
      </section>

      {/* SECTION 5 — SYSTEM ARCHITECTURE */}
      <section
        id="architecture"
        aria-labelledby="architecture-heading"
        className="space-y-6 scroll-mt-24"
      >
        <ShowcaseSectionHeader
          id="architecture-heading"
          eyebrow="04 · End-to-End Request Flow"
          title="System Architecture"
          description="Request path from validated browser input through Next.js, FastAPI middleware, and frozen PyTorch CPU inference."
        />
        <ShowcaseArchitecture />
      </section>

      {/* SECTION 6 — SCIENTIFIC RESULTS */}
      <section id="results" aria-labelledby="results-heading" className="space-y-6 scroll-mt-24">
        <ShowcaseSectionHeader
          id="results-heading"
          eyebrow="05 · Independent Evaluation Cohorts"
          title="Scientific Results"
          description="All three cohorts below use distinct datasets or protocols and are intentionally reported separately at fixed threshold 0.50."
          accentClass="text-cosmos-emerald"
        />

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
          {SEPARATE_COHORTS.map((cohort) => (
            <article
              key={cohort.id}
              className={`sci-card flex flex-col gap-4 border ${cohort.borderClass} p-5 sm:p-6`}
            >
              <div className="space-y-1.5">
                <p
                  className={`font-mono text-[11px] font-semibold uppercase tracking-wider ${cohort.accentClass}`}
                >
                  {cohort.badge}
                </p>
                <h3 className="text-lg font-semibold text-white">{cohort.title}</h3>
                <p className="text-xs leading-relaxed text-slate-300">
                  {cohort.sampleSummary}
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sr-only">
                    <tr>
                      <th>Metric</th>
                      <th>Value</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.07]">
                    {cohort.metrics.map((m) => (
                      <tr key={m.label}>
                        <td className="py-2.5 pr-3 text-slate-300">
                          <span className="block font-medium text-slate-200">{m.label}</span>
                          {m.detail ? (
                            <span className="font-mono text-[10.5px] text-slate-400">
                              {m.detail}
                            </span>
                          ) : null}
                        </td>
                        <td
                          className={`py-2.5 text-right font-mono text-sm font-semibold tabular-nums ${cohort.accentClass}`}
                        >
                          {m.value}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <p className="mt-auto rounded-xl border border-white/[0.07] bg-black/30 p-3 text-[11.5px] leading-relaxed text-slate-300">
                {cohort.caveat}
              </p>

              <p className="font-mono text-[10.5px] text-slate-400 break-all">
                Source: {cohort.sourcePath}
              </p>
            </article>
          ))}
        </div>

        <p className="rounded-xl border border-white/[0.08] bg-white/[0.03] px-4 py-3 text-xs leading-relaxed text-slate-300">
          <strong className="text-white">Independent targets vs. correlated windows:</strong>{" "}
          Multiple transit windows originate from the same host star and share orbital and
          noise characteristics. Independent evaluation is always anchored at the{" "}
          <strong>target (star) level</strong> — never by treating windows as independent
          stars. Cohorts are not combined or implied to be directly comparable.
        </p>
      </section>

      {/* SECTION 7 — PROJECT GALLERY */}
      <section id="gallery" aria-labelledby="gallery-heading" className="space-y-6 scroll-mt-24">
        <ShowcaseSectionHeader
          id="gallery-heading"
          eyebrow="06 · Authentic Visuals"
          title="Project Gallery"
          description="Genuine deployed screenshots, Kepler DR25 preprocessing figures, and evaluation diagnostics. Select any image to open full resolution."
        />
        <ShowcaseGallery items={GALLERY_ITEMS} />
      </section>

      {/* SECTION 8 — EXPLAINER VIDEOS */}
      <section id="videos" aria-labelledby="videos-heading" className="space-y-6 scroll-mt-24">
        <ShowcaseSectionHeader
          id="videos-heading"
          eyebrow="07 · Visual Walkthroughs"
          title="Explainer Videos"
          description="Two independently composed editions (16:9 landscape and 9:16 vertical) produced with approved narration and synchronized subtitles."
        />
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {EXPLAINER_VIDEOS.map((video) => (
            <ShowcaseMediaCard key={video.id} video={video} />
          ))}
        </div>
        <p className="text-xs leading-relaxed text-slate-400">
          Hybrid media hosting: large master MP4 files are kept outside the frontend Git
          bundle and link directly to YouTube (16:9 landscape and YouTube Shorts / 9:16).
          No video bytes are auto-downloaded on page load.
        </p>
      </section>

      {/* SECTION 9 — PRESENTATION */}
      <section
        id="presentation"
        aria-labelledby="presentation-heading"
        className="space-y-6 scroll-mt-24"
      >
        <ShowcaseSectionHeader
          id="presentation-heading"
          eyebrow="08 · Technical Slide Deck"
          title="20-Slide Project Presentation"
          description="Comprehensive technical deck covering transit physics, Kepler DR25 data provenance, ExoplanetCNN1D architecture, separate cohort evaluations, and scientific limitations."
        />
        <div className="sci-card grid grid-cols-1 items-center gap-6 overflow-hidden p-5 sm:p-7 lg:grid-cols-12">
          <div className="overflow-hidden rounded-xl border border-cosmos-cyan/30 bg-[#040914] p-2 lg:col-span-6">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src="/showcase/presentation-cover.png"
              alt="Title slide cover of the 20-slide ExoSight technical presentation PDF"
              loading="lazy"
              decoding="async"
              className="block h-auto w-full rounded-lg object-contain"
            />
          </div>
          <div className="space-y-4 lg:col-span-6">
            <div className="flex flex-wrap items-center gap-2">
              <span className="sci-badge border-cosmos-cyan/35 bg-cosmos-cyan/10 text-sky-200">
                <Presentation className="h-3 w-3" aria-hidden="true" />
                20 Slides · 16:9
              </span>
              <span className="sci-badge border-white/15 bg-white/[0.04] text-slate-200">
                PDF · 1.26 MB
              </span>
            </div>
            <h3 className="text-xl font-semibold text-white">
              ExoSight — Technical Presentation (PDF)
            </h3>
            <p className="text-sm leading-relaxed text-slate-300">
              Exported directly from the editable PowerPoint master with native typography,
              live hyperlinks, verified V1 / Track B / V3 results, the authentic{" "}
              <code className="font-mono text-xs text-cosmos-cyan">K00875.01</code> window
              case study, and transparent limitation disclosures.
            </p>
            <div className="flex flex-wrap items-center gap-3 pt-1">
              <a
                href={PROJECT_LINKS.presentationPdf}
                target="_blank"
                rel="noopener noreferrer"
                className="sci-btn-primary"
              >
                <FileText className="h-4 w-4" aria-hidden="true" />
                View Presentation
              </a>
              <a
                href={PROJECT_LINKS.presentationPdf}
                download="exosight_presentation.pdf"
                className="sci-btn-secondary"
              >
                <Download className="h-4 w-4" aria-hidden="true" />
                Download PDF
              </a>
            </div>
            {PROJECT_LINKS.presentationPptxUrl ? (
              <a
                href={PROJECT_LINKS.presentationPptxUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 text-xs font-medium text-cosmos-cyan hover:underline"
              >
                Download Editable PPTX (GitHub Release)
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            ) : (
              <p className="font-mono text-[11px] text-slate-400">
                Editable PPTX (3.26 MB) is preserved locally for future GitHub Release asset
                attachment (kept out of frontend bundle).
              </p>
            )}
          </div>
        </div>
      </section>

      {/* SECTION 10 — SCIENTIFIC RESPONSIBILITY */}
      <section
        id="responsibility"
        aria-labelledby="responsibility-heading"
        className="space-y-6 scroll-mt-24"
      >
        <ShowcaseSectionHeader
          id="responsibility-heading"
          eyebrow="09 · Transparent Disclosures"
          title="Scientific Responsibility"
          accentClass="text-cosmos-amber"
        />
        <div className="rounded-2xl border border-cosmos-amber/35 bg-cosmos-amber/[0.07] p-6 backdrop-blur-xl sm:p-7">
          <div className="flex items-start gap-3">
            <ShieldAlert
              className="mt-0.5 h-6 w-6 shrink-0 text-cosmos-amber"
              aria-hidden="true"
            />
            <div className="space-y-4 text-sm leading-relaxed text-amber-100/95">
              <p className="text-base font-semibold text-amber-200">
                ExoSight is an experimental screening platform. A model-generated screening
                probability does not independently confirm or rule out an exoplanet.
              </p>
              <ul className="list-disc space-y-2 pl-5 text-xs leading-relaxed text-amber-100/90 sm:text-sm">
                <li>
                  <strong>False positives &amp; false negatives:</strong> Astrophysical
                  signals (e.g., eclipsing binaries) can mimic transits, and valid transits
                  can be missed. On V3 (n = 50), 18/50 targets were misclassified (15 FP, 3
                  FN).
                </li>
                <li>
                  <strong>Limited evaluation cohorts:</strong> Held-out test sets contain 15
                  (V1), 45 (Track B), and 50 (V3) independent stars, yielding wide
                  uncertainty bounds.
                </li>
                <li>
                  <strong>Correlated transit windows:</strong> Multiple windows from the same
                  host star share noise and orbital properties and are never counted as
                  independent stars.
                </li>
                <li>
                  <strong>Cumulative KOI vs. DR25 provenance:</strong> Labels come from
                  mutable cumulative <code className="font-mono">koi_disposition</code>{" "}
                  (<code className="font-mono">unverified_cumulative_vs_dr25</code>); DR25
                  Robovetter agreement is not independently verified.
                </li>
                <li>
                  <strong>Missing external checks:</strong> Pixel centroid shifts (TPFs),
                  radial velocities, Gaia RUWE imaging, and stellar parameters are absent
                  from the local catalogue.
                </li>
                <li>
                  <strong>Independent project:</strong> Data sourced from the NASA Exoplanet
                  Archive and STScI/MAST Kepler DR25 Open Data archive. No NASA endorsement,
                  sponsorship, or affiliation is implied.
                </li>
              </ul>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 11 — PROJECT RESOURCES */}
      <section
        id="resources"
        aria-labelledby="resources-heading"
        className="space-y-6 scroll-mt-24"
      >
        <ShowcaseSectionHeader
          id="resources-heading"
          eyebrow="10 · Explore Further"
          title="Project Resources"
          description="Direct links to the live deployment, source repository, published v1.0.0 release, and security documentation."
        />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {RESOURCE_CARDS.map((card) => (
            <a
              key={card.href}
              href={card.href}
              target="_blank"
              rel="noopener noreferrer"
              className={`sci-card group flex flex-col justify-between gap-4 border ${card.accent} p-5 transition focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan`}
            >
              <div className="space-y-2">
                <p
                  className={`font-mono text-[10.5px] font-semibold uppercase tracking-wider ${card.tagColor}`}
                >
                  {card.label}
                </p>
                <h3 className="text-base font-semibold text-white group-hover:text-cosmos-cyan">
                  {card.title}
                </h3>
                <p className="text-xs leading-relaxed text-slate-300">{card.desc}</p>
              </div>
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-100 group-hover:text-cosmos-cyan">
                {card.cta}
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </span>
            </a>
          ))}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/[0.08] bg-white/[0.02] px-5 py-3.5 text-xs text-slate-400">
          <span className="inline-flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-cosmos-emerald" aria-hidden="true" />
            Original ExoSight code: MIT License. NASA/STScI data remains governed by source
            terms.
          </span>
          <Link
            href="/about"
            className="inline-flex items-center gap-1 font-medium text-cosmos-cyan hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
          >
            Read full About &amp; disclosures
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>
      </section>
    </div>
  );
}
