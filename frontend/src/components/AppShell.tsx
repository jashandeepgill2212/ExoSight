"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  ChevronDown,
  Compass,
  FileText,
  FlaskConical,
  GitBranch,
  Home,
  Info,
  Menu,
  Orbit,
  Search,
  ShieldAlert,
  ShieldQuestion,
  Sigma,
  Sparkles,
  Waves,
  X,
} from "lucide-react";
import { SpaceBackground } from "./SpaceBackground";

const NAV_ITEMS = [
  { href: "/", label: "Home", icon: Home },
  { href: "/overview", label: "Overview", icon: Compass },
  { href: "/predict", label: "Predict", icon: Orbit },
  { href: "/performance", label: "Performance", icon: BarChart3 },
  { href: "/methodology", label: "Methodology", icon: GitBranch },
  { href: "/about", label: "About", icon: Info },
];

const LAB_ITEMS = [
  { href: "/explorer", label: "Candidate Explorer", icon: Search, desc: "9,564 NASA KOI rows" },
  { href: "/transit-lab", label: "Transit Analysis Lab", icon: Waves, desc: "Raw, cleaned & folded flux" },
  { href: "/diagnostics", label: "FP Diagnostics Engine", icon: ShieldQuestion, desc: "Heuristic vetting checks" },
  { href: "/explain", label: "Explainable AI", icon: Sparkles, desc: "IG, Input×Grad & Occlusion" },
  { href: "/uncertainty", label: "Uncertainty Engine", icon: Sigma, desc: "5-seed Track B ensemble" },
  { href: "/models", label: "Model Comparison Lab", icon: FlaskConical, desc: "Track A vs Track B" },
  { href: "/data-quality", label: "Data Quality Monitor", icon: Activity, desc: "Conservation & flags" },
  { href: "/reports", label: "Scientific Reports", icon: FileText, desc: "Print-ready HTML/SVG PDF" },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [labOpen, setLabOpen] = useState(false);
  const labRef = useRef<HTMLDivElement>(null);
  const labActive = LAB_ITEMS.some((item) => pathname === item.href);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (labRef.current && !labRef.current.contains(e.target as Node)) {
        setLabOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  return (
    <div className="relative flex min-h-screen flex-col overflow-x-clip">
      <SpaceBackground />

      <header className="sticky top-0 z-40 border-b border-white/[0.08] bg-[#02050c]/65 backdrop-blur-2xl">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-2 px-4 sm:px-6 lg:px-4 xl:gap-4 xl:px-8">
          <Link
            href="/"
            className="flex shrink-0 items-center gap-2 whitespace-nowrap rounded-lg focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan xl:gap-3"
          >
            <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-cosmos-cyan/40 bg-gradient-to-br from-sky-400/20 to-violet-500/20 text-cosmos-cyan shadow-[0_0_16px_rgba(56,189,248,0.18)]">
              <Orbit className="h-5 w-5" aria-hidden="true" />
            </span>
            <div className="leading-tight">
              <p className="text-sm font-semibold tracking-tight text-white">
                ExoSight
              </p>
              <p className="text-[10px] uppercase tracking-[0.14em] text-sky-300/75">
                Transit Intelligence
              </p>
            </div>
          </Link>

          <nav
            aria-label="Primary navigation"
            className="hidden items-center gap-0.5 rounded-full border border-white/[0.08] bg-white/[0.03] p-1 lg:flex xl:gap-1"
          >
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = pathname === href;
              return (
                <Link
                  key={href}
                  href={href}
                  className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full px-2.5 py-1.5 text-[12px] font-medium transition-colors duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan motion-reduce:transition-none xl:gap-1.5 xl:px-3.5 xl:text-[13px] ${
                    active
                      ? "bg-cosmos-cyan/15 text-cosmos-cyan shadow-[inset_0_0_0_1px_rgba(56,189,248,0.3)]"
                      : "text-slate-300 hover:bg-white/[0.06] hover:text-white"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>{label}</span>
                </Link>
              );
            })}
            <div ref={labRef} className="relative">
              <button
                type="button"
                aria-haspopup="menu"
                aria-expanded={labOpen}
                onClick={() => setLabOpen((prev) => !prev)}
                className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full px-2.5 py-1.5 text-[12px] font-medium transition-colors duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan xl:gap-1.5 xl:px-3.5 xl:text-[13px] ${
                  labActive
                    ? "bg-violet-500/20 text-violet-200 shadow-[inset_0_0_0_1px_rgba(167,139,250,0.4)]"
                    : "text-slate-300 hover:bg-white/[0.06] hover:text-white"
                }`}
              >
                <FlaskConical className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Lab</span>
                <ChevronDown className={`h-3 w-3 transition-transform ${labOpen ? "rotate-180" : ""}`} aria-hidden="true" />
              </button>
              {labOpen && (
                <div
                  role="menu"
                  className="absolute right-0 mt-2 w-64 rounded-2xl border border-white/[0.12] bg-[#060d1c]/95 p-2 shadow-2xl backdrop-blur-2xl"
                >
                  <p className="px-2.5 pb-1.5 pt-1 text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-400">
                    V2 Research Hubs
                  </p>
                  {LAB_ITEMS.map(({ href, label, icon: Icon, desc }) => {
                    const active = pathname === href;
                    return (
                      <Link
                        key={href}
                        href={href}
                        role="menuitem"
                        onClick={() => setLabOpen(false)}
                        className={`flex items-start gap-2.5 rounded-xl px-2.5 py-2 transition ${
                          active
                            ? "bg-cosmos-cyan/15 text-cosmos-cyan"
                            : "text-slate-200 hover:bg-white/[0.06]"
                        }`}
                      >
                        <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                        <span className="leading-tight">
                          <span className="block text-xs font-semibold">{label}</span>
                          <span className="block text-[11px] text-slate-400">{desc}</span>
                        </span>
                      </Link>
                    );
                  })}
                </div>
              )}
            </div>
          </nav>

          <div className="hidden shrink-0 lg:flex">
            <Link
              href="/predict"
              className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border border-cosmos-cyan/40 bg-cosmos-cyan/10 px-3 py-1.5 text-xs font-semibold text-sky-200 transition hover:bg-cosmos-cyan/20 hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan xl:px-4"
            >
              Launch Screener
            </Link>
          </div>

          <button
            type="button"
            className="inline-flex items-center justify-center rounded-xl border border-white/[0.12] bg-white/[0.04] p-2 text-slate-200 hover:bg-white/[0.1] focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan lg:hidden"
            aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((prev) => !prev)}
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>

        {mobileOpen && (
          <nav
            aria-label="Mobile navigation"
            className="border-t border-white/[0.08] bg-[#02050c]/95 px-4 py-3 backdrop-blur-2xl lg:hidden"
          >
            <div className="flex flex-col gap-1">
              {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
                const active = pathname === href;
                return (
                  <Link
                    key={href}
                    href={href}
                    onClick={() => setMobileOpen(false)}
                    className={`flex items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-sm font-medium ${
                      active
                        ? "border border-cosmos-cyan/30 bg-cosmos-cyan/12 text-cosmos-cyan"
                        : "text-slate-300 hover:bg-white/[0.05] hover:text-white"
                    }`}
                  >
                    <Icon className="h-4 w-4" aria-hidden="true" />
                    <span>{label}</span>
                  </Link>
                );
              })}
              <p className="mt-2 border-t border-white/[0.08] px-3.5 pt-3 text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-400">
                Lab / Explorer
              </p>
              {LAB_ITEMS.map(({ href, label, icon: Icon }) => {
                const active = pathname === href;
                return (
                  <Link
                    key={href}
                    href={href}
                    onClick={() => setMobileOpen(false)}
                    className={`flex items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-sm font-medium ${
                      active
                        ? "border border-violet-400/35 bg-violet-500/15 text-violet-200"
                        : "text-slate-300 hover:bg-white/[0.05] hover:text-white"
                    }`}
                  >
                    <Icon className="h-4 w-4" aria-hidden="true" />
                    <span>{label}</span>
                  </Link>
                );
              })}
            </div>
          </nav>
        )}
      </header>

      <main className="relative z-10 mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6 sm:py-10 lg:px-8">
        {children}
      </main>

      <footer className="relative z-10 mt-16 border-t border-white/[0.07] bg-[#02050c]/85 backdrop-blur-xl">
        <div className="mx-auto grid max-w-7xl gap-6 px-4 py-8 text-xs text-slate-400 sm:px-6 md:grid-cols-3 lg:px-8">
          <div className="md:col-span-2">
            <div className="flex items-start gap-2.5">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-cosmos-amber" aria-hidden="true" />
              <p className="leading-relaxed">
                <strong className="text-slate-200">Responsible Scientific Use:</strong>{" "}
                ExoSight produces automated screening probabilities from an experimental
                PyTorch 1D CNN trained on 99 NASA Kepler DR25 pilot targets. Outputs are{" "}
                <strong className="text-slate-200">not</strong> independent confirmation or
                disproof of an exoplanet.
              </p>
            </div>
          </div>
          <div className="flex flex-col gap-1 md:items-end md:text-right">
            <Link
              href="/showcase"
              className="text-xs font-medium text-cosmos-cyan transition hover:text-sky-200 hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-cosmos-cyan"
            >
              Portfolio Showcase →
            </Link>
            <p className="font-mono text-[11px] text-slate-400">
              NASA Exoplanet Archive · STScI / MAST
            </p>
            <p className="text-[11px] text-slate-500">
              Independent scientific AI platform
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
}
